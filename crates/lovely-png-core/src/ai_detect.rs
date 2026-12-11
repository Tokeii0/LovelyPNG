use crate::decoder::{decode_document, encode_scanlines_to_idat, FilterStrategy};
use crate::metadata::{
    extract_ai_info, extract_text_entries, parse_exif_info, AiGenerationInfo, AiSource, ExifTag,
    TextEntry,
};
use crate::optimize::{build_chunk, document_disk_bytes, refresh_chunk_crc};
use crate::types::{
    ChunkId, ChunkType, ColorType, CoreError, IhdrInfo, PngDocument, PreviewOptions,
    RgbaImageBuffer,
};
use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::f32::consts::PI;
use std::io::Read;

// ---------------------------------------------------------------------------
// Public Data Types
// ---------------------------------------------------------------------------

/// High-level AI generation verdict for an analyzed PNG document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AiVerdict {
    ConfirmedAi,
    LikelyAi,
    Suspicious,
    LikelyOrganic,
}

impl AiVerdict {
    pub fn label_zh(self) -> &'static str {
        match self {
            AiVerdict::ConfirmedAi => "确定为 AI 生成",
            AiVerdict::LikelyAi => "高度疑似 AI 生成",
            AiVerdict::Suspicious => "存在 AI 特征 · 建议复核",
            AiVerdict::LikelyOrganic => "偏向实拍或常规图像",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            AiVerdict::ConfirmedAi => "Confirmed AI-Generated",
            AiVerdict::LikelyAi => "Likely AI-Generated",
            AiVerdict::Suspicious => "Suspicious · Review Advised",
            AiVerdict::LikelyOrganic => "Likely Organic / Standard",
        }
    }
}

/// Original container format of an analyzed image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ImageSourceFormat {
    Png,
    Jpeg,
    Webp,
    Bmp,
    Gif,
    Tiff,
    Other,
}

impl ImageSourceFormat {
    pub fn label(self) -> &'static str {
        match self {
            ImageSourceFormat::Png => "PNG",
            ImageSourceFormat::Jpeg => "JPEG",
            ImageSourceFormat::Webp => "WebP",
            ImageSourceFormat::Bmp => "BMP",
            ImageSourceFormat::Gif => "GIF",
            ImageSourceFormat::Tiff => "TIFF",
            ImageSourceFormat::Other => "Image",
        }
    }
}

fn default_source_format_png() -> ImageSourceFormat {
    ImageSourceFormat::Png
}

/// Source category for an individual AI forensic evidence item.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AiEvidenceKind {
    HardMetadata,
    C2paCredential,
    NationalAigc,
    StealthWatermark,
    NeuralModel,
    SpectralFft,
    NoiseResidual,
    PatchConsistency,
    ResolutionCodec,
    CameraExif,
}

/// Output produced by an offline neural ONNX AI-detection model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeuralModelResult {
    pub model_id: String,
    pub model_name: String,
    pub ai_probability: f32,
    pub real_probability: f32,
    pub tta_crops: usize,
    pub inference_ms: u64,
}

/// Architectural specialty and generational coverage of an offline neural detector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelSpecialty {
    FrontierModernAi,
    FaceDeepfake,
    ThreeClassSynthetic,
    CrossGeneratorForensics,
    GeneralLightweight,
    LegacyDiffusion,
    Custom,
}

impl ModelSpecialty {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::FrontierModernAi => "2026 前沿生成取证",
            Self::FaceDeepfake => "人脸与换脸专精",
            Self::ThreeClassSynthetic => "AI/换脸/实拍三分类",
            Self::CrossGeneratorForensics => "跨模型泛化取证",
            Self::GeneralLightweight => "轻量通用检测",
            Self::LegacyDiffusion => "经典扩散检测",
            Self::Custom => "自定义模型",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::FrontierModernAi => "Frontier 2026 Modern AI",
            Self::FaceDeepfake => "Face & Deepfake Specialist",
            Self::ThreeClassSynthetic => "3-Class AI / Deepfake / Real",
            Self::CrossGeneratorForensics => "Cross-Generator Forensics",
            Self::GeneralLightweight => "Lightweight General",
            Self::LegacyDiffusion => "Legacy Diffusion",
            Self::Custom => "Custom Model",
        }
    }

    /// Specialist consensus weight for whole-image global inference.
    pub fn global_weight(self) -> f32 {
        match self {
            Self::FrontierModernAi => 1.35,
            Self::CrossGeneratorForensics => 1.25,
            Self::ThreeClassSynthetic => 1.00,
            Self::FaceDeepfake => 0.90,
            Self::GeneralLightweight => 0.85,
            Self::LegacyDiffusion => 0.70,
            Self::Custom => 0.95,
        }
    }

    /// Specialist consensus weight when evaluating detected face crops.
    pub fn face_weight(self) -> f32 {
        match self {
            Self::FaceDeepfake => 1.45,
            Self::ThreeClassSynthetic => 1.30,
            Self::FrontierModernAi => 1.25,
            Self::CrossGeneratorForensics => 1.15,
            Self::GeneralLightweight => 0.85,
            Self::LegacyDiffusion => 0.60,
            Self::Custom => 0.95,
        }
    }

    /// Specialist consensus weight for local tile and effective score aggregation.
    pub fn local_weight(self) -> f32 {
        match self {
            Self::FrontierModernAi => 1.30,
            Self::FaceDeepfake => 1.25,
            Self::ThreeClassSynthetic => 1.15,
            Self::CrossGeneratorForensics => 1.20,
            Self::GeneralLightweight => 0.85,
            Self::LegacyDiffusion => 0.65,
            Self::Custom => 0.95,
        }
    }

    /// Returns true for modern or specialist models whose strong positive signal
    /// should not be diluted away by legacy diffusion blind spots.
    pub fn is_high_recall_specialist(self) -> bool {
        matches!(
            self,
            Self::FrontierModernAi
                | Self::FaceDeepfake
                | Self::CrossGeneratorForensics
                | Self::ThreeClassSynthetic
        )
    }

    /// Returns true for models specialized in face deepfakes or modern facial synthesis.
    pub fn is_face_specialist(self) -> bool {
        matches!(
            self,
            Self::FaceDeepfake | Self::ThreeClassSynthetic | Self::FrontierModernAi
        )
    }
}

/// Three-class softmax breakdown (`Artificial`, `Deepfake`, `Real`) produced by
/// multi-class synthetic content detectors.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ThreeClassProbs {
    pub artificial: f32,
    pub deepfake: f32,
    pub real: f32,
}

impl ThreeClassProbs {
    /// Combined non-real synthetic probability (`artificial + deepfake`, clamped to `0.0..=1.0`).
    pub fn synthetic_prob(self) -> f32 {
        let art = if self.artificial.is_finite() {
            self.artificial.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let df = if self.deepfake.is_finite() {
            self.deepfake.clamp(0.0, 1.0)
        } else {
            0.0
        };
        (art + df).clamp(0.0, 1.0)
    }
}

/// Face bounding box detected by the face detector along with aggregated neural fake scores.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectedFaceRegion {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub detect_score: f32,
    pub best_fake_prob: f32,
    pub mean_fake_prob: f32,
    pub top_model_name: String,
}

/// Local spatial tile evaluated during balanced multi-view neural scanning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeuralTileScore {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub is_face_region: bool,
    pub fake_prob: f32,
    pub top_model_name: String,
}

/// Detailed multi-view (global + face crop + local tile + background) result from one neural model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerModelEnsembleEntry {
    pub model_id: String,
    pub model_name: String,
    pub specialty: ModelSpecialty,
    pub specialty_zh: String,
    pub specialty_en: String,
    pub global_ai_prob: f32,
    pub face_max_prob: Option<f32>,
    pub local_max_prob: f32,
    pub background_median_prob: f32,
    pub local_vs_bg_delta: f32,
    pub effective_prob: f32,
    pub three_class: Option<ThreeClassProbs>,
    pub three_class_face: Option<ThreeClassProbs>,
    pub tta_views: usize,
    pub inference_ms: u64,
    pub verdict_zh: String,
    pub verdict_en: String,
}

/// High-level recommendation synthesized by the specialist-weighted neural ensemble engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EnsembleRecommendationKind {
    LocalFaceSwapOrInpaint,
    FullImageAiGenerated,
    ModelDisagreementReview,
    SuspiciousSynthetic,
    ConsistentAuthentic,
}

impl EnsembleRecommendationKind {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::LocalFaceSwapOrInpaint => "高度疑似局部换脸 / 局部 AI 重绘",
            Self::FullImageAiGenerated => "高置信全图 AI 生成",
            Self::ModelDisagreementReview => "模型存在架构或局部视角分歧 · 倾向疑似，建议复核",
            Self::SuspiciousSynthetic => "中度疑似 AI 或局部合成 · 建议结合画布复核",
            Self::ConsistentAuthentic => "多模型一致偏向真实拍摄",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::LocalFaceSwapOrInpaint => "Suspected Local Face-Swap or AI Inpainting",
            Self::FullImageAiGenerated => "High-Confidence Full-Image AI Generation",
            Self::ModelDisagreementReview => "Model Disagreement · Suspicious, Review Advised",
            Self::SuspiciousSynthetic => "Moderately Suspicious AI / Composite · Review Advised",
            Self::ConsistentAuthentic => "Consistent Multi-Model Authentic / Real",
        }
    }
}

/// Complete specialist-weighted, face-aware, and disagreement-aware multi-model ensemble report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeuralEnsembleReport {
    pub recommendation: EnsembleRecommendationKind,
    pub recommended_confidence: f32,
    pub effective_ai_probability: f32,
    pub global_consensus_prob: f32,
    pub face_consensus_prob: Option<f32>,
    pub local_peak_prob: f32,
    pub background_consensus_prob: f32,
    pub local_vs_bg_delta: f32,
    pub face_detector_used: bool,
    pub detected_faces: Vec<DetectedFaceRegion>,
    pub local_tiles: Vec<NeuralTileScore>,
    pub model_entries: Vec<PerModelEnsembleEntry>,
    pub max_model_spread: f32,
    pub total_inference_ms: u64,
    pub title_zh: String,
    pub title_en: String,
    pub reason_zh: String,
    pub reason_en: String,
    pub disagreement_note_zh: Option<String>,
    pub disagreement_note_en: Option<String>,
}

/// Evidentiary weight of an individual forensic finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AiEvidenceStrength {
    Conclusive,
    Strong,
    Moderate,
    Weak,
    CounterEvidence,
}

/// Single explainable evidence entry contributing to the AI detection verdict.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AiEvidenceItem {
    pub kind: AiEvidenceKind,
    pub strength: AiEvidenceStrength,
    pub score_delta: f32,
    pub title_zh: String,
    pub title_en: String,
    pub detail_zh: String,
    pub detail_en: String,
    pub explain_zh: String,
    pub explain_en: String,
    pub chunk_index: Option<usize>,
}

/// Decoded NovelAI / WebUI Stealth PNGInfo invisible LSB watermark payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StealthWatermarkInfo {
    pub mode: String,
    pub compressed: bool,
    pub alpha_channel: bool,
    pub payload_bytes: usize,
    pub decoded_text: String,
}

/// Extracted C2PA Content Credentials provenance summary (`caBX` or XMP).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct C2paInfo {
    pub has_cabx_chunk: bool,
    pub has_xmp_c2pa: bool,
    pub digital_source_type: Option<String>,
    pub claim_generator: Option<String>,
    pub chunk_index: Option<usize>,
    pub snippet: String,
}

/// Extracted Chinese National Standard AIGC metadata (`AIGC` text chunk JSON).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NationalAigcInfo {
    pub label: Option<String>,
    pub content_producer: Option<String>,
    pub produce_id: Option<String>,
    pub raw_json: String,
    pub chunk_index: Option<usize>,
}

/// Per-signal normalized scores (`0.0..=100.0`) and safety guard flag.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AiSignalScores {
    pub provenance_score: f32,
    pub spectral_fft_score: f32,
    pub noise_residual_score: f32,
    pub patch_consistency_score: f32,
    pub codec_fingerprint_score: f32,
    pub is_graphic_or_low_color: bool,
}

/// Full offline multi-signal AI detection and visual forensics report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AiDetectionReport {
    pub verdict: AiVerdict,
    pub confidence: f32,
    pub has_hard_evidence: bool,
    pub detected_tools: Vec<String>,
    pub summary_zh: String,
    pub summary_en: String,
    pub caveat_zh: String,
    pub caveat_en: String,
    pub scores: AiSignalScores,
    pub evidence: Vec<AiEvidenceItem>,
    pub ai_metadata: Option<AiGenerationInfo>,
    pub c2pa: Option<C2paInfo>,
    pub national_aigc: Option<NationalAigcInfo>,
    pub stealth_watermark: Option<StealthWatermarkInfo>,
    pub patch_grid_w: usize,
    pub patch_grid_h: usize,
    pub patch_scores: Vec<f32>,
    pub fft_size: usize,
    pub fft_log_magnitude: Vec<f32>,
    pub fft_peak_coords: Vec<(usize, usize)>,
    #[serde(default)]
    pub neural_result: Option<NeuralModelResult>,
    #[serde(default = "default_source_format_png")]
    pub source_format: ImageSourceFormat,
}

/// Visual overlay mode for inspecting AI forensic signals directly on the canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AiCanvasVisualMode {
    PatchHeatmap,
    NoiseResidual,
    FftSpectrum,
}

impl AiCanvasVisualMode {
    pub fn label_zh(self) -> &'static str {
        match self {
            AiCanvasVisualMode::PatchHeatmap => "局部异常热力图",
            AiCanvasVisualMode::NoiseResidual => "高频噪声残差",
            AiCanvasVisualMode::FftSpectrum => "2D 频谱图",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            AiCanvasVisualMode::PatchHeatmap => "Patch Heatmap",
            AiCanvasVisualMode::NoiseResidual => "Noise Residual",
            AiCanvasVisualMode::FftSpectrum => "2D FFT Spectrum",
        }
    }

    pub fn guide_zh(self) -> &'static str {
        match self {
            AiCanvasVisualMode::PatchHeatmap => {
                "暖琥珀至珊瑚红区域表示局部噪声与纹理统计显著偏离整图基线，深蓝灰区域表示分布平稳。"
            }
            AiCanvasVisualMode::NoiseResidual => {
                "青白高亮显示像素级高频细节与颗粒分布，实拍通常颗粒均匀，过度平滑或合成拼接处会呈暗斑。"
            }
            AiCanvasVisualMode::FftSpectrum => {
                "中心为低频亮度、外围为高频纹理，琥珀色圆环标出偏离中心轴的周期性上采样尖峰。"
            }
        }
    }

    pub fn guide_en(self) -> &'static str {
        match self {
            AiCanvasVisualMode::PatchHeatmap => {
                "Amber-to-coral regions highlight blocks whose noise and texture statistics deviate from the image baseline."
            }
            AiCanvasVisualMode::NoiseResidual => {
                "Cyan-white highlights high-frequency micro-noise; natural photos show even grain while over-smoothed areas stay dark."
            }
            AiCanvasVisualMode::FftSpectrum => {
                "Center represents low frequencies and edges high frequencies; amber rings mark off-axis periodic upsampler peaks."
            }
        }
    }
}

/// Summary returned by `strip_all_ai_traces`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AiStripSummary {
    pub removed_text_chunks: usize,
    pub removed_cabx_chunks: usize,
    pub cleared_stealth_pixels: usize,
    pub bytes_saved: usize,
}

// ---------------------------------------------------------------------------
// Constants & Signatures
// ---------------------------------------------------------------------------

const MAX_STEALTH_PAYLOAD_BYTES: usize = 2 * 1024 * 1024;
const MAX_STEALTH_DECOMPRESSED_BYTES: usize = 4 * 1024 * 1024;

/// Canonical (min_dim, max_dim) pairs commonly output natively by diffusion/AI models.
const AI_NATIVE_DIMS: &[(u32, u32)] = &[
    (512, 512),
    (512, 768),
    (512, 896),
    (512, 1024),
    (640, 1536),
    (768, 768),
    (768, 1024),
    (768, 1152),
    (768, 1344),
    (768, 1408),
    (832, 1216),
    (896, 1152),
    (896, 1280),
    (960, 1280),
    (1024, 1024),
    (1024, 1536),
    (1024, 1792),
    (1088, 1920),
    (1152, 1536),
    (1280, 1280),
    (1344, 1728),
    (1408, 1408),
    (1536, 1536),
    (2048, 2048),
];

const KNOWN_AI_GENERATORS: &[(&str, &str)] = &[
    ("openai", "OpenAI"),
    ("dall-e", "OpenAI / DALL-E"),
    ("dall·e", "OpenAI / DALL-E"),
    ("gpt-4o", "OpenAI / GPT-4o"),
    ("chatgpt", "OpenAI / ChatGPT"),
    ("adobe firefly", "Adobe Firefly"),
    ("firefly", "Adobe Firefly"),
    ("google imagen", "Google Imagen"),
    ("imagen", "Google Imagen"),
    ("synthid", "Google SynthID"),
    ("gemini", "Google Gemini"),
    ("midjourney", "Midjourney"),
    ("dreamina", "Jimeng / Dreamina"),
    ("jimeng", "Jimeng / Dreamina"),
    ("即梦", "即梦 / Dreamina"),
    ("doubao", "Doubao"),
    ("豆包", "豆包 / Doubao"),
    ("kling", "Kling"),
    ("可灵", "可灵 / Kling"),
    ("wanxiang", "Tongyi Wanxiang"),
    ("万相", "通义万相"),
    ("hunyuan", "Tencent Hunyuan"),
    ("混元", "腾讯混元"),
    ("ideogram", "Ideogram"),
    ("leonardo", "Leonardo AI"),
    ("black forest labs", "FLUX / Black Forest Labs"),
    ("stability ai", "Stability AI"),
];

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn push_unique_tool(tools: &mut Vec<String>, label: impl Into<String>) {
    let s = label.into();
    if !s.is_empty() && !tools.iter().any(|existing| existing == &s) {
        tools.push(s);
    }
}

fn sanitize_snippet(raw: &str, max_chars: usize) -> String {
    let cleaned: String = raw
        .chars()
        .map(|ch| match ch {
            '!' | '！' => '.',
            c if c.is_control() => ' ',
            c => c,
        })
        .collect();
    let collapsed: String = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out: String = collapsed.chars().take(max_chars).collect();
    if collapsed.chars().count() > max_chars {
        out.push_str("...");
    }
    out
}

fn extract_printable_runs(bytes: &[u8]) -> String {
    let mut out = String::new();
    let mut cur = String::new();
    for &b in bytes {
        if (0x20..=0x7E).contains(&b) {
            cur.push(b as char);
        } else {
            if cur.len() >= 4 {
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(&cur);
            }
            cur.clear();
        }
    }
    if cur.len() >= 4 {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&cur);
    }
    out
}

fn is_cabx_chunk(chunk_type: ChunkType) -> bool {
    chunk_type.0.eq_ignore_ascii_case(b"caBX")
}

fn chunk_index_map(doc: &PngDocument) -> HashMap<ChunkId, usize> {
    doc.chunks
        .iter()
        .enumerate()
        .map(|(idx, c)| (c.id, idx))
        .collect()
}

fn parse_ihdr(doc: &PngDocument) -> Option<IhdrInfo> {
    let chunk = doc.first_chunk(ChunkType::IHDR)?;
    IhdrInfo::from_bytes(&chunk.data).ok()
}

// ---------------------------------------------------------------------------
// 1. Hard Provenance Detectors (Text Metadata, C2PA, National AIGC, Stealth)
// ---------------------------------------------------------------------------

struct HardProvenanceOutcome {
    has_hard_evidence: bool,
    conclusive_count: usize,
    detected_tools: Vec<String>,
    evidence: Vec<AiEvidenceItem>,
    ai_metadata: Option<AiGenerationInfo>,
    c2pa: Option<C2paInfo>,
    national_aigc: Option<NationalAigcInfo>,
    stealth_watermark: Option<StealthWatermarkInfo>,
    has_informational_c2pa: bool,
}

fn detect_generator_name(haystack_lower: &str) -> Option<String> {
    for &(needle, canonical) in KNOWN_AI_GENERATORS {
        if haystack_lower.contains(needle) {
            return Some(canonical.to_string());
        }
    }
    None
}

fn detect_digital_source_type(haystack: &str) -> Option<String> {
    let lower = haystack.to_ascii_lowercase();
    let known = [
        (
            "compositewithtrainedalgorithmicmedia",
            "compositeWithTrainedAlgorithmicMedia",
        ),
        ("trainedalgorithmicmedia", "trainedAlgorithmicMedia"),
        ("algorithmicmedia", "algorithmicMedia"),
        ("compositewithalgorithmicmedia", "compositeWithAlgorithmicMedia"),
        ("digitalcapture", "digitalCapture"),
        ("compositecapture", "compositeCapture"),
    ];
    for &(needle, canonical) in &known {
        if lower.contains(needle) {
            return Some(canonical.to_string());
        }
    }
    None
}

fn is_ai_digital_source_type(dst: &str) -> bool {
    let lower = dst.to_ascii_lowercase();
    lower.contains("algorithmicmedia")
}

fn detect_c2pa(
    doc: &PngDocument,
    entries: &[TextEntry],
    idx_map: &HashMap<ChunkId, usize>,
) -> Option<(C2paInfo, bool)> {
    let mut has_cabx_chunk = false;
    let mut has_xmp_c2pa = false;
    let mut chunk_index: Option<usize> = None;
    let mut combined_text = String::new();

    for (idx, chunk) in doc.chunks.iter().enumerate() {
        if is_cabx_chunk(chunk.chunk_type) {
            has_cabx_chunk = true;
            if chunk_index.is_none() {
                chunk_index = Some(idx);
            }
            let text = match std::str::from_utf8(&chunk.data) {
                Ok(s) => s.to_owned(),
                Err(_) => extract_printable_runs(&chunk.data),
            };
            if !text.is_empty() {
                if !combined_text.is_empty() {
                    combined_text.push(' ');
                }
                combined_text.push_str(&text);
            }
        }
    }

    for entry in entries {
        let kw_low = entry.keyword.to_ascii_lowercase();
        let txt_low = entry.text.to_ascii_lowercase();
        let is_xmp = kw_low.contains("xmp") || kw_low == "xml:com.adobe.xmp";
        let mentions_c2pa = txt_low.contains("c2pa")
            || txt_low.contains("jumb")
            || txt_low.contains("trainedalgorithmicmedia")
            || txt_low.contains("digitalsourcetype");

        if (is_xmp && mentions_c2pa) || txt_low.contains("trainedalgorithmicmedia") {
            has_xmp_c2pa = true;
            if chunk_index.is_none() {
                chunk_index = idx_map.get(&entry.chunk_id).copied();
            }
            if !combined_text.is_empty() {
                combined_text.push(' ');
            }
            combined_text.push_str(&entry.text);
        }
    }

    if !has_cabx_chunk && !has_xmp_c2pa {
        return None;
    }

    let combined_lower = combined_text.to_ascii_lowercase();
    let digital_source_type = detect_digital_source_type(&combined_text);
    let claim_generator = detect_generator_name(&combined_lower);
    let snippet = sanitize_snippet(&combined_text, 200);

    let is_ai_claim = digital_source_type
        .as_deref()
        .is_some_and(is_ai_digital_source_type)
        || claim_generator.is_some();

    let info = C2paInfo {
        has_cabx_chunk,
        has_xmp_c2pa,
        digital_source_type,
        claim_generator,
        chunk_index,
        snippet,
    };
    Some((info, is_ai_claim))
}

fn json_field_as_string(obj: &serde_json::Map<String, serde_json::Value>, key: &str) -> Option<String> {
    obj.iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .and_then(|(_, v)| match v {
            serde_json::Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_owned()),
            serde_json::Value::Number(n) => Some(n.to_string()),
            serde_json::Value::Bool(b) => Some(b.to_string()),
            _ => None,
        })
}

fn friendly_aigc_producer_label(producer: Option<&str>) -> String {
    let Some(p) = producer.filter(|s| !s.trim().is_empty()) else {
        return "国标 AIGC 标识".to_string();
    };
    let low = p.to_ascii_lowercase();
    if low.contains("doubao") || p.contains("豆包") {
        "国标 AIGC · 豆包".to_string()
    } else if low.contains("jimeng") || low.contains("dreamina") || p.contains("即梦") {
        "国标 AIGC · 即梦".to_string()
    } else if low.contains("kling") || p.contains("可灵") {
        "国标 AIGC · 可灵".to_string()
    } else if low.contains("hunyuan") || p.contains("混元") {
        "国标 AIGC · 腾讯混元".to_string()
    } else if low.contains("wanxiang") || low.contains("tongyi") || p.contains("万相") {
        "国标 AIGC · 通义万相".to_string()
    } else {
        format!("国标 AIGC · {}", sanitize_snippet(p, 36))
    }
}

fn detect_national_aigc(
    entries: &[TextEntry],
    idx_map: &HashMap<ChunkId, usize>,
) -> Option<NationalAigcInfo> {
    for entry in entries {
        let kw_is_aigc = entry.keyword.eq_ignore_ascii_case("AIGC");
        let trimmed = entry.text.trim();

        if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
            if let Some(root_obj) = val.as_object() {
                let target_obj = root_obj
                    .iter()
                    .find(|(k, v)| k.eq_ignore_ascii_case("AIGC") && v.is_object())
                    .and_then(|(_, v)| v.as_object())
                    .unwrap_or(root_obj);

                let label = json_field_as_string(target_obj, "Label");
                let content_producer = json_field_as_string(target_obj, "ContentProducer");
                let produce_id = json_field_as_string(target_obj, "ProduceID");

                let has_aigc_keys = content_producer.is_some()
                    || produce_id.is_some()
                    || (kw_is_aigc && label.is_some())
                    || root_obj
                        .keys()
                        .any(|k| k.eq_ignore_ascii_case("AIGC"));

                if kw_is_aigc || has_aigc_keys {
                    let raw_json = serde_json::to_string_pretty(&val)
                        .unwrap_or_else(|_| trimmed.to_owned());
                    return Some(NationalAigcInfo {
                        label,
                        content_producer,
                        produce_id,
                        raw_json,
                        chunk_index: idx_map.get(&entry.chunk_id).copied(),
                    });
                }
            }
        } else if kw_is_aigc && !trimmed.is_empty() {
            return Some(NationalAigcInfo {
                label: None,
                content_producer: None,
                produce_id: None,
                raw_json: trimmed.to_owned(),
                chunk_index: idx_map.get(&entry.chunk_id).copied(),
            });
        }
    }
    None
}

/// Column-major MSB-first bit reader for NovelAI / WebUI Stealth PNGInfo.
struct StealthBitReader<'a> {
    buf: &'a RgbaImageBuffer,
    rgb_mode: bool,
    x: usize,
    y: usize,
    ch: usize, // 0, 1, 2 in RGB mode; unused in Alpha mode
}

impl<'a> StealthBitReader<'a> {
    fn new(buf: &'a RgbaImageBuffer, rgb_mode: bool) -> Self {
        Self {
            buf,
            rgb_mode,
            x: 0,
            y: 0,
            ch: 0,
        }
    }

    #[inline]
    fn next_bit(&mut self) -> Option<u8> {
        let w = self.buf.width as usize;
        let h = self.buf.height as usize;
        if self.x >= w || self.y >= h {
            return None;
        }
        let px_off = (self.y * w + self.x) * 4;
        if px_off + 4 > self.buf.pixels.len() {
            return None;
        }
        let bit = if self.rgb_mode {
            let b = self.buf.pixels[px_off + self.ch] & 1;
            self.ch += 1;
            if self.ch >= 3 {
                self.ch = 0;
                self.y += 1;
                if self.y >= h {
                    self.y = 0;
                    self.x += 1;
                }
            }
            b
        } else {
            let b = self.buf.pixels[px_off + 3] & 1;
            self.y += 1;
            if self.y >= h {
                self.y = 0;
                self.x += 1;
            }
            b
        };
        Some(bit)
    }

    fn read_byte(&mut self) -> Option<u8> {
        let mut val = 0u8;
        for _ in 0..8 {
            val = (val << 1) | self.next_bit()?;
        }
        Some(val)
    }

    fn read_exact(&mut self, len: usize) -> Option<Vec<u8>> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.read_byte()?);
        }
        Some(out)
    }
}

fn try_decode_stealth_mode(
    buf: &RgbaImageBuffer,
    rgb_mode: bool,
) -> Option<StealthWatermarkInfo> {
    let total_pixels = (buf.width as usize).saturating_mul(buf.height as usize);
    let total_bits = total_pixels.saturating_mul(if rgb_mode { 3 } else { 1 });
    // Minimum: 15-byte magic (120 bits) + 4-byte bit length (32 bits) + 8 bits payload
    if total_bits < 160 {
        return None;
    }

    let mut reader = StealthBitReader::new(buf, rgb_mode);
    let magic = reader.read_exact(15)?;
    let (mode, compressed) = if rgb_mode {
        if magic.as_slice() == b"stealth_rgbinfo" {
            ("stealth_rgbinfo", false)
        } else if magic.as_slice() == b"stealth_rgbcomp" {
            ("stealth_rgbcomp", true)
        } else {
            return None;
        }
    } else if magic.as_slice() == b"stealth_pnginfo" {
        ("stealth_pnginfo", false)
    } else if magic.as_slice() == b"stealth_pngcomp" {
        ("stealth_pngcomp", true)
    } else {
        return None;
    };

    let len_bytes = reader.read_exact(4)?;
    let bit_len = u32::from_be_bytes([len_bytes[0], len_bytes[1], len_bytes[2], len_bytes[3]]) as usize;
    if bit_len == 0 || bit_len > MAX_STEALTH_PAYLOAD_BYTES * 8 {
        return None;
    }
    let remaining_bits = total_bits.saturating_sub(152);
    if bit_len > remaining_bits {
        return None;
    }

    let byte_len = bit_len.div_ceil(8);
    let raw_payload = reader.read_exact(byte_len)?;

    let text_bytes = if compressed {
        let mut dec = GzDecoder::new(raw_payload.as_slice());
        let mut limited = dec.by_ref().take((MAX_STEALTH_DECOMPRESSED_BYTES + 1) as u64);
        let mut out = Vec::new();
        limited.read_to_end(&mut out).ok()?;
        if out.is_empty() || out.len() > MAX_STEALTH_DECOMPRESSED_BYTES {
            return None;
        }
        out
    } else {
        raw_payload
    };

    let decoded_text = String::from_utf8(text_bytes).ok()?;
    let trimmed = decoded_text.trim();
    if trimmed.is_empty() {
        return None;
    }

    Some(StealthWatermarkInfo {
        mode: mode.to_string(),
        compressed,
        alpha_channel: !rgb_mode,
        payload_bytes: byte_len,
        decoded_text,
    })
}

fn detect_stealth_watermark(buf: &RgbaImageBuffer) -> Option<StealthWatermarkInfo> {
    try_decode_stealth_mode(buf, false).or_else(|| try_decode_stealth_mode(buf, true))
}

fn detect_extended_text_ai_tools(
    entries: &[TextEntry],
    idx_map: &HashMap<ChunkId, usize>,
) -> Vec<(String, String, Option<usize>)> {
    let mut found: Vec<(String, String, Option<usize>)> = Vec::new();
    let mut seen_names: HashSet<String> = HashSet::new();

    let mut push = |tool: &str, detail: String, idx: Option<usize>| {
        if seen_names.insert(tool.to_string()) {
            found.push((tool.to_string(), detail, idx));
        }
    };

    for entry in entries {
        let kw = entry.keyword.to_ascii_lowercase();
        let txt = entry.text.trim();
        let txt_low = txt.to_ascii_lowercase();
        let idx = idx_map.get(&entry.chunk_id).copied();

        if kw == "parameters" && (txt_low.contains("forge") || txt_low.contains("reforge")) {
            push(
                "SD WebUI Forge",
                format!("文本块 `{}` 包含 Forge 参数指纹", entry.keyword),
                idx,
            );
        }
        if kw == "invokeai_metadata" || kw == "sd-metadata" {
            push(
                "InvokeAI",
                format!("文本块 `{}` 包含 InvokeAI 生成参数", entry.keyword),
                idx,
            );
        }
        if kw == "fooocus_scheme" || (kw == "comment" && txt_low.contains("\"fooocus_scheme\"")) {
            push(
                "Fooocus",
                format!("文本块 `{}` 包含 Fooocus 生成方案", entry.keyword),
                idx,
            );
        }
        if kw == "sui_image_params" || txt_low.contains("\"sui_image_params\"") {
            push(
                "SwarmUI",
                format!("文本块 `{}` 包含 SwarmUI 生成参数", entry.keyword),
                idx,
            );
        }
        if (kw == "description"
            && (txt_low.contains("--v ")
                || txt_low.contains("--ar ")
                || txt_low.contains("job id:")
                || txt_low.contains("job id ")))
            || (kw == "author" && txt_low.contains("midjourney"))
            || (kw == "software" && txt_low.contains("midjourney"))
        {
            push(
                "Midjourney",
                format!("文本块 `{}` 包含 Midjourney 命令行参数或作者标识", entry.keyword),
                idx,
            );
        }
        if txt_low.contains("draw things")
            && matches!(
                kw.as_str(),
                "software" | "usercomment" | "xml:com.adobe.xmp" | "comment" | "parameters"
            )
        {
            push(
                "Draw Things",
                format!("文本块 `{}` 标识由 Draw Things 生成", entry.keyword),
                idx,
            );
        }
        if txt_low.contains("diffusionbee")
            && matches!(kw.as_str(), "software" | "comment" | "parameters" | "description")
        {
            push(
                "DiffusionBee",
                format!("文本块 `{}` 标识由 DiffusionBee 生成", entry.keyword),
                idx,
            );
        }
        if txt_low.contains("civitai")
            && matches!(kw.as_str(), "parameters" | "comment" | "software" | "extra")
        {
            push(
                "Civitai",
                format!("文本块 `{}` 包含 Civitai 资源与生成记录", entry.keyword),
                idx,
            );
        }
        if txt_low.contains("tensor.art") || txt_low.contains("tensorart") {
            push(
                "TensorArt",
                format!("文本块 `{}` 包含 TensorArt 平台生成记录", entry.keyword),
                idx,
            );
        }
    }

    found
}

fn find_chunk_index_for_ai_source(
    source: AiSource,
    entries: &[TextEntry],
    idx_map: &HashMap<ChunkId, usize>,
) -> Option<usize> {
    let entry = match source {
        AiSource::StableDiffusionA1111 => entries
            .iter()
            .find(|e| e.keyword.eq_ignore_ascii_case("parameters")),
        AiSource::ComfyUi => entries
            .iter()
            .find(|e| e.keyword.eq_ignore_ascii_case("workflow") || e.keyword.eq_ignore_ascii_case("prompt")),
        AiSource::NovelAi => entries.iter().find(|e| {
            e.keyword.eq_ignore_ascii_case("Software")
                && e.text.to_ascii_lowercase().contains("novelai")
        }).or_else(|| entries.iter().find(|e| e.keyword.eq_ignore_ascii_case("Comment"))),
        AiSource::GenericAi | AiSource::Unknown => entries.iter().find(|e| {
            matches!(
                e.keyword.to_ascii_lowercase().as_str(),
                "sd-metadata" | "invokeai_metadata" | "dream" | "prompt" | "software"
            )
        }),
    }?;
    idx_map.get(&entry.chunk_id).copied()
}

fn run_hard_provenance(
    doc: &PngDocument,
    entries: &[TextEntry],
    idx_map: &HashMap<ChunkId, usize>,
    pixel_buf: Option<&RgbaImageBuffer>,
) -> HardProvenanceOutcome {
    let mut detected_tools = Vec::new();
    let mut evidence = Vec::new();
    let mut conclusive_count = 0usize;
    let mut has_informational_c2pa = false;

    // 1. Standard AI metadata via metadata::extract_ai_info
    let ai_metadata = extract_ai_info(doc);
    if let Some(ref info) = ai_metadata {
        for &src in &info.sources_detected {
            let tool_name = match src {
                AiSource::StableDiffusionA1111 => "Stable Diffusion WebUI (A1111)",
                AiSource::ComfyUi => "ComfyUI",
                AiSource::NovelAi => "NovelAI",
                AiSource::GenericAi => info.software.as_deref().unwrap_or("AI Generator"),
                AiSource::Unknown => continue,
            };
            push_unique_tool(&mut detected_tools, tool_name);
            conclusive_count += 1;
            let chunk_index = find_chunk_index_for_ai_source(src, entries, idx_map);
            let mut detail_parts_zh = Vec::new();
            let mut detail_parts_en = Vec::new();
            if let Some(ref model) = info.model {
                detail_parts_zh.push(format!("模型 {}", sanitize_snippet(model, 48)));
                detail_parts_en.push(format!("Model {}", sanitize_snippet(model, 48)));
            }
            if let Some(ref steps) = info.steps {
                detail_parts_zh.push(format!("步数 {}", sanitize_snippet(steps, 16)));
                detail_parts_en.push(format!("Steps {}", sanitize_snippet(steps, 16)));
            }
            if let Some(ref sampler) = info.sampler {
                detail_parts_zh.push(format!("采样器 {}", sanitize_snippet(sampler, 32)));
                detail_parts_en.push(format!("Sampler {}", sanitize_snippet(sampler, 32)));
            }
            if let Some(ref seed) = info.seed {
                detail_parts_zh.push(format!("种子 {}", sanitize_snippet(seed, 24)));
                detail_parts_en.push(format!("Seed {}", sanitize_snippet(seed, 24)));
            }
            let detail_zh = if detail_parts_zh.is_empty() {
                format!("在 PNG 文本块中检测到完整的 {tool_name} 生成元数据。")
            } else {
                format!("检测到 {tool_name} 生成参数：{}。", detail_parts_zh.join(" · "))
            };
            let detail_en = if detail_parts_en.is_empty() {
                format!("Found embedded {tool_name} generation metadata in PNG text chunks.")
            } else {
                format!("Found {tool_name} parameters: {}.", detail_parts_en.join(" · "))
            };

            evidence.push(AiEvidenceItem {
                kind: AiEvidenceKind::HardMetadata,
                strength: AiEvidenceStrength::Conclusive,
                score_delta: 96.0,
                title_zh: format!("检测到 {tool_name} 生成元数据"),
                title_en: format!("{tool_name} generation metadata detected"),
                detail_zh,
                detail_en,
                explain_zh: "AI 绘图软件在导出 PNG 时会将提示词、随机种子、模型或节点工作流写入 tEXt/iTXt 文本块，属于直接可核验的硬证据。".to_string(),
                explain_en: "AI image tools embed prompts, seeds, model names, or node workflows into PNG text chunks on export, providing directly verifiable provenance.".to_string(),
                chunk_index,
            });
        }
    }

    // 1b. Extended AI tool signatures (Midjourney / Forge / InvokeAI / Fooocus / SwarmUI / etc.)
    for (tool, detail_zh, chunk_index) in detect_extended_text_ai_tools(entries, idx_map) {
        let already_in_tools = detected_tools.iter().any(|t| t == &tool);
        push_unique_tool(&mut detected_tools, &tool);
        if !already_in_tools {
            conclusive_count += 1;
            evidence.push(AiEvidenceItem {
                kind: AiEvidenceKind::HardMetadata,
                strength: AiEvidenceStrength::Conclusive,
                score_delta: 95.0,
                title_zh: format!("检测到 {tool} 专属元数据标识"),
                title_en: format!("{tool} metadata signature detected"),
                detail_zh,
                detail_en: format!("PNG text chunk contains explicit {tool} generation signature."),
                explain_zh: "该文本块键名或参数结构是对应 AI 绘图平台的专有格式，常规相机与绘图软件不会自动写入此类字段。".to_string(),
                explain_en: "This text chunk key or parameter structure is specific to the identified AI generator and is not written by standard cameras or photo editors.".to_string(),
                chunk_index,
            });
        }
    }

    // 2. C2PA Content Credentials (`caBX` chunk & XMP)
    let mut c2pa_out = None;
    if let Some((c2pa_info, is_ai_claim)) = detect_c2pa(doc, entries, idx_map) {
        if is_ai_claim {
            conclusive_count += 1;
            let gen_label = c2pa_info
                .claim_generator
                .as_deref()
                .map(|g| format!("C2PA · {g}"))
                .unwrap_or_else(|| "C2PA · AI Content Credentials".to_string());
            push_unique_tool(&mut detected_tools, gen_label);

            let source_label = c2pa_info
                .digital_source_type
                .as_deref()
                .unwrap_or("AI Claim Generator");
            let gen_desc = c2pa_info
                .claim_generator
                .as_deref()
                .unwrap_or("未具名签发方");
            let gen_desc_en = c2pa_info
                .claim_generator
                .as_deref()
                .unwrap_or("Unspecified issuer");
            let container = match (c2pa_info.has_cabx_chunk, c2pa_info.has_xmp_c2pa) {
                (true, true) => "caBX 与 XMP",
                (true, false) => "caBX 数据块",
                (false, true) => "XMP 元数据",
                (false, false) => "元数据",
            };
            let container_en = match (c2pa_info.has_cabx_chunk, c2pa_info.has_xmp_c2pa) {
                (true, true) => "caBX chunk and XMP",
                (true, false) => "caBX chunk",
                (false, true) => "XMP metadata",
                (false, false) => "metadata",
            };

            evidence.push(AiEvidenceItem {
                kind: AiEvidenceKind::C2paCredential,
                strength: AiEvidenceStrength::Conclusive,
                score_delta: 98.0,
                title_zh: "检测到 C2PA AI 生成内容凭据".to_string(),
                title_en: "C2PA AI Content Credentials detected".to_string(),
                detail_zh: format!(
                    "在 {container} 中发现 C2PA 声明（来源类型：{source_label}，签发工具：{gen_desc}）。"
                ),
                detail_en: format!(
                    "Found C2PA manifest in {container_en} (digitalSourceType: {source_label}, generator: {gen_desc_en})."
                ),
                explain_zh: "C2PA 是国际通用的内容溯源凭据标准，OpenAI、Adobe Firefly、Google 等平台会在生成图中嵌入 caBX 块或 XMP 声明标明算法生成来源。".to_string(),
                explain_en: "C2PA Content Credentials is an industry provenance standard used by OpenAI, Adobe Firefly, Google, and others to declare algorithmic image generation inside caBX or XMP blocks.".to_string(),
                chunk_index: c2pa_info.chunk_index,
            });
        } else {
            has_informational_c2pa = true;
            let is_digital_capture = c2pa_info
                .digital_source_type
                .as_deref()
                .is_some_and(|s| s.eq_ignore_ascii_case("digitalCapture"));
            let (strength, score_delta) = if is_digital_capture {
                (AiEvidenceStrength::CounterEvidence, -18.0)
            } else {
                (AiEvidenceStrength::Moderate, 0.0)
            };
            evidence.push(AiEvidenceItem {
                kind: AiEvidenceKind::C2paCredential,
                strength,
                score_delta,
                title_zh: "检测到 C2PA 内容凭据（未含明确 AI 声明）".to_string(),
                title_en: "C2PA Content Credentials found (no explicit AI claim)".to_string(),
                detail_zh: format!(
                    "发现 C2PA 结构，来源类型：{}，未出现 trainedAlgorithmicMedia 或已知 AI 签发方声明。",
                    c2pa_info
                        .digital_source_type
                        .as_deref()
                        .unwrap_or("未声明")
                ),
                detail_en: format!(
                    "C2PA structure present (source type: {}), without trainedAlgorithmicMedia or a known AI generator claim.",
                    c2pa_info
                        .digital_source_type
                        .as_deref()
                        .unwrap_or("unspecified")
                ),
                explain_zh: "部分现代相机与修图软件也会写入 C2PA 溯源凭据，仅凭存在 caBX 块本身并不能判定为 AI 生成。".to_string(),
                explain_en: "Modern cameras and photo editors also embed C2PA provenance manifests, so the mere presence of caBX does not by itself imply AI generation.".to_string(),
                chunk_index: c2pa_info.chunk_index,
            });
        }
        c2pa_out = Some(c2pa_info);
    }

    // 3. Chinese National Standard AIGC Metadata
    let national_aigc = detect_national_aigc(entries, idx_map);
    if let Some(ref aigc) = national_aigc {
        conclusive_count += 1;
        let tool_label = friendly_aigc_producer_label(aigc.content_producer.as_deref());
        push_unique_tool(&mut detected_tools, tool_label);

        let producer_disp = aigc
            .content_producer
            .as_deref()
            .map(|s| sanitize_snippet(s, 48))
            .unwrap_or_else(|| "未填写".to_string());
        let label_disp = aigc.label.as_deref().unwrap_or("-");
        let id_disp = aigc
            .produce_id
            .as_deref()
            .map(|s| sanitize_snippet(s, 40))
            .unwrap_or_else(|| "-".to_string());

        evidence.push(AiEvidenceItem {
            kind: AiEvidenceKind::NationalAigc,
            strength: AiEvidenceStrength::Conclusive,
            score_delta: 98.0,
            title_zh: "检测到国标 AIGC 隐式生成标识".to_string(),
            title_en: "National Standard AIGC metadata detected".to_string(),
            detail_zh: format!(
                "文本块 AIGC 声明 Label={label_disp}，生成服务商：{producer_disp}，内容编号：{id_disp}。"
            ),
            detail_en: format!(
                "AIGC text chunk declares Label={label_disp}, ContentProducer={producer_disp}, ProduceID={id_disp}."
            ),
            explain_zh: "依据《人工智能生成合成内容标识办法》，合规平台会在 PNG 文本块中写入标准 AIGC JSON 元数据以声明内容由人工智能生成。".to_string(),
            explain_en: "Under China's AIGC labeling standard, compliant platforms embed an AIGC JSON text chunk recording Label, ContentProducer, and ProduceID.".to_string(),
            chunk_index: aigc.chunk_index,
        });
    }

    // 4. NovelAI / WebUI Stealth PNGInfo Invisible LSB Watermark
    let stealth_watermark = pixel_buf.and_then(detect_stealth_watermark);
    if let Some(ref stealth) = stealth_watermark {
        conclusive_count += 1;
        let is_novelai = stealth.decoded_text.contains("\"uc\"")
            || stealth.decoded_text.to_ascii_lowercase().contains("novelai")
            || stealth.decoded_text.contains("\"sampler\"");
        let tool_label = if is_novelai {
            "NovelAI (Stealth 隐形水印)".to_string()
        } else {
            format!("Stealth PNGInfo ({})", stealth.mode)
        };
        push_unique_tool(&mut detected_tools, tool_label);

        let channel_zh = if stealth.alpha_channel {
            "Alpha 透明通道最低位 (LSB)"
        } else {
            "RGB 交错通道最低位 (LSB)"
        };
        let channel_en = if stealth.alpha_channel {
            "Alpha channel LSB"
        } else {
            "RGB interleaved LSB"
        };
        let comp_zh = if stealth.compressed {
            "GZIP 压缩"
        } else {
            "明文 UTF-8"
        };
        let comp_en = if stealth.compressed {
            "GZIP-compressed"
        } else {
            "uncompressed UTF-8"
        };
        let preview = sanitize_snippet(&stealth.decoded_text, 120);

        evidence.push(AiEvidenceItem {
            kind: AiEvidenceKind::StealthWatermark,
            strength: AiEvidenceStrength::Conclusive,
            score_delta: 99.0,
            title_zh: format!("解码出像素级隐形水印 ({})", stealth.mode),
            title_en: format!("Decoded pixel-level stealth watermark ({})", stealth.mode),
            detail_zh: format!(
                "从逐列 {channel_zh} 中提取出 {} 字节（{comp_zh}）隐藏生成信息，预览：{}",
                stealth.payload_bytes, preview
            ),
            detail_en: format!(
                "Extracted {} bytes ({comp_en}) of hidden generation info from column-major {channel_en}. Preview: {}",
                stealth.payload_bytes, preview
            ),
            explain_zh: "即使图片外部的文本块已被彻底删除，NovelAI 与部分 WebUI 插件仍会把生成参数隐藏在像素最低有效位中，肉眼不可见但可被完整还原。".to_string(),
            explain_en: "Even after all text chunks are stripped, NovelAI and WebUI stealth plugins hide generation parameters inside pixel least-significant bits invisible to the human eye.".to_string(),
            chunk_index: doc
                .chunks
                .iter()
                .position(|c| c.chunk_type == ChunkType::IDAT),
        });
    }

    HardProvenanceOutcome {
        has_hard_evidence: conclusive_count > 0,
        conclusive_count,
        detected_tools,
        evidence,
        ai_metadata,
        c2pa: c2pa_out,
        national_aigc,
        stealth_watermark,
        has_informational_c2pa,
    }
}

// ---------------------------------------------------------------------------
// 2. Pure-Rust 2D Radix-2 FFT Spectral Analyzer
// ---------------------------------------------------------------------------

fn fft_1d_in_place(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    if n <= 1 || !n.is_power_of_two() {
        return;
    }

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    // Iterative Cooley-Tukey butterflies
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = -2.0 * PI / (len as f32);
        let wlen_re = angle.cos();
        let wlen_im = angle.sin();

        let mut i = 0usize;
        while i < n {
            let mut w_re = 1.0f32;
            let mut w_im = 0.0f32;
            for k in 0..half {
                let u_idx = i + k;
                let v_idx = u_idx + half;
                let u_re = re[u_idx];
                let u_im = im[u_idx];
                let v_re = re[v_idx] * w_re - im[v_idx] * w_im;
                let v_im = re[v_idx] * w_im + im[v_idx] * w_re;

                re[u_idx] = u_re + v_re;
                im[u_idx] = u_im + v_im;
                re[v_idx] = u_re - v_re;
                im[v_idx] = u_im - v_im;

                let next_w_re = w_re * wlen_re - w_im * wlen_im;
                let next_w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_w_re;
                w_im = next_w_im;
            }
            i += len;
        }
        len <<= 1;
    }
}

#[inline]
fn rgba_luma(buf: &RgbaImageBuffer, x: usize, y: usize) -> f32 {
    let w = buf.width as usize;
    let off = (y * w + x) * 4;
    let r = buf.pixels[off] as f32;
    let g = buf.pixels[off + 1] as f32;
    let b = buf.pixels[off + 2] as f32;
    let a = buf.pixels[off + 3] as f32 / 255.0;
    ((0.299 * r + 0.587 * g + 0.114 * b) / 255.0) * a
}

fn sample_luma_bilinear(buf: &RgbaImageBuffer, fx: f32, fy: f32) -> f32 {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w == 0 || h == 0 {
        return 0.0;
    }
    let fx = fx.clamp(0.0, (w - 1) as f32);
    let fy = fy.clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let c00 = rgba_luma(buf, x0, y0);
    let c10 = rgba_luma(buf, x1, y0);
    let c01 = rgba_luma(buf, x0, y1);
    let c11 = rgba_luma(buf, x1, y1);
    let top = c00 + (c10 - c00) * tx;
    let bot = c01 + (c11 - c01) * tx;
    top + (bot - top) * ty
}

struct SpectralFftResult {
    fft_size: usize,
    fft_log_magnitude: Vec<f32>,
    fft_peak_coords: Vec<(usize, usize)>,
    score: f32,
    max_peak_z: f32,
    high_freq_dropoff_ratio: f32,
}

fn median_of_slice(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[mid]
    } else {
        0.5 * (vals[mid - 1] + vals[mid])
    }
}

fn analyze_spectral_fft(buf: &RgbaImageBuffer, is_graphic: bool) -> SpectralFftResult {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 4 || h < 4 || buf.pixels.len() < w * h * 4 {
        return SpectralFftResult {
            fft_size: 64,
            fft_log_magnitude: vec![0.0; 64 * 64],
            fft_peak_coords: Vec::new(),
            score: 0.0,
            max_peak_z: 0.0,
            high_freq_dropoff_ratio: 1.0,
        };
    }

    let n: usize = if w >= 256 && h >= 256 {
        256
    } else if w >= 128 && h >= 128 {
        128
    } else {
        64
    };

    // Extract N×N luminance patch: center crop when <= 1024 and large enough, else bilinear resample
    let mut patch = vec![0.0f32; n * n];
    let mut sum = 0.0f32;
    let use_center_crop = w >= n && h >= n && w <= 1024 && h <= 1024;
    if use_center_crop {
        let ox = (w - n) / 2;
        let oy = (h - n) / 2;
        for y in 0..n {
            for x in 0..n {
                let v = rgba_luma(buf, ox + x, oy + y);
                patch[y * n + x] = v;
                sum += v;
            }
        }
    } else {
        let sx_scale = (w.saturating_sub(1)) as f32 / (n.saturating_sub(1)).max(1) as f32;
        let sy_scale = (h.saturating_sub(1)) as f32 / (n.saturating_sub(1)).max(1) as f32;
        for y in 0..n {
            let fy = y as f32 * sy_scale;
            for x in 0..n {
                let fx = x as f32 * sx_scale;
                let v = sample_luma_bilinear(buf, fx, fy);
                patch[y * n + x] = v;
                sum += v;
            }
        }
    }

    let mean = sum / (n * n) as f32;

    // 2D Hann window
    let hann: Vec<f32> = (0..n)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / (n - 1) as f32).cos()))
        .collect();

    let mut re = vec![0.0f32; n * n];
    let mut im = vec![0.0f32; n * n];
    for y in 0..n {
        let wy = hann[y];
        let row_off = y * n;
        for x in 0..n {
            re[row_off + x] = (patch[row_off + x] - mean) * wy * hann[x];
        }
    }

    // 1D FFT along rows
    for y in 0..n {
        let start = y * n;
        fft_1d_in_place(&mut re[start..start + n], &mut im[start..start + n]);
    }

    // 1D FFT along columns
    let mut col_re = vec![0.0f32; n];
    let mut col_im = vec![0.0f32; n];
    for x in 0..n {
        for y in 0..n {
            col_re[y] = re[y * n + x];
            col_im[y] = im[y * n + x];
        }
        fft_1d_in_place(&mut col_re, &mut col_im);
        for y in 0..n {
            re[y * n + x] = col_re[y];
            im[y * n + x] = col_im[y];
        }
    }

    // Shift DC to center (n/2, n/2) and compute log magnitude
    let half = n / 2;
    let mut raw_log = vec![0.0f32; n * n];
    let mut max_log = 0.0f32;
    for y in 0..n {
        let sy = (y + half) % n;
        for x in 0..n {
            let sx = (x + half) % n;
            let mag = re[y * n + x].hypot(im[y * n + x]);
            let lm = (1.0 + mag).ln();
            raw_log[sy * n + sx] = lm;
            if lm > max_log {
                max_log = lm;
            }
        }
    }

    // Normalize log-magnitude to 0.0..=1.0 for visualization
    let inv_max = if max_log > 1e-6 { 1.0 / max_log } else { 0.0 };
    let fft_log_magnitude: Vec<f32> = raw_log.iter().map(|&v| (v * inv_max).clamp(0.0, 1.0)).collect();

    // Radial-ring statistics (excluding central DC disk and horizontal/vertical axis cross)
    let max_ring = ((half as f32) * std::f32::consts::SQRT_2).ceil() as usize + 2;
    let mut ring_bins: Vec<Vec<f32>> = vec![Vec::new(); max_ring];
    let dc_excl = ((n as f32) * 0.11).max(6.0);
    let axis_excl = (n / 48).max(3) as isize;

    let mut all_off_axis = Vec::new();
    for y in 0..n {
        let dy = y as isize - half as isize;
        if dy.abs() <= axis_excl {
            continue;
        }
        for x in 0..n {
            let dx = x as isize - half as isize;
            if dx.abs() <= axis_excl {
                continue;
            }
            let r = ((dx * dx + dy * dy) as f32).sqrt();
            if r < dc_excl {
                continue;
            }
            let ring_idx = (r.round() as usize).min(max_ring - 1);
            let val = raw_log[y * n + x];
            ring_bins[ring_idx].push(val);
            all_off_axis.push(val);
        }
    }

    let global_median = median_of_slice(&mut all_off_axis);
    let mut ring_median = vec![0.0f32; max_ring];
    let mut ring_mad = vec![0.25f32; max_ring];
    for r in 0..max_ring {
        if ring_bins[r].len() < 8 {
            continue;
        }
        let med = median_of_slice(&mut ring_bins[r]);
        ring_median[r] = med;
        let mut devs: Vec<f32> = ring_bins[r].iter().map(|&v| (v - med).abs()).collect();
        let mad = median_of_slice(&mut devs);
        ring_mad[r] = mad.max(0.18);
    }

    // Detect off-axis periodic spikes that are strict local 3x3 maxima
    let mut candidate_peaks: Vec<(f32, usize, usize)> = Vec::new();
    for y in 1..n - 1 {
        let dy = y as isize - half as isize;
        if dy.abs() <= axis_excl {
            continue;
        }
        for x in 1..n - 1 {
            let dx = x as isize - half as isize;
            if dx.abs() <= axis_excl {
                continue;
            }
            let r = ((dx * dx + dy * dy) as f32).sqrt();
            if r < dc_excl {
                continue;
            }
            let ring_idx = (r.round() as usize).min(max_ring - 1);
            if ring_bins[ring_idx].len() < 8 {
                continue;
            }
            let val = raw_log[y * n + x];
            let med = ring_median[ring_idx];
            let mad = ring_mad[ring_idx];

            // Must stand well above both local ring median and global spectral floor
            if val < global_median + 1.35 || val < med + 1.15 {
                continue;
            }
            let z = (val - med) / mad;
            let ratio = val / med.max(0.25);
            if z < 5.5 || ratio < 1.38 {
                continue;
            }

            // Local 3x3 maximum check
            let mut is_local_max = true;
            for oy in (y - 1)..=(y + 1) {
                for ox in (x - 1)..=(x + 1) {
                    if ox == x && oy == y {
                        continue;
                    }
                    if raw_log[oy * n + ox] > val {
                        is_local_max = false;
                        break;
                    }
                }
                if !is_local_max {
                    break;
                }
            }
            if is_local_max {
                candidate_peaks.push((z, x, y));
            }
        }
    }

    // Also inspect pure Nyquist corner (0, 0) / (0, n/2) / (n/2, 0) for 2x2 checkerboard artifacts
    // (2x2 alternating pattern puts its peak at frequency (N/2, N/2) -> shifted coordinate (0, 0)!)
    let corner_val = raw_log[0];
    let outer_ring = (half.saturating_sub(4)).min(max_ring - 1);
    let outer_med = ring_median[outer_ring].max(global_median);
    let outer_mad = ring_mad[outer_ring].max(0.22);
    let corner_z = (corner_val - outer_med) / outer_mad;
    if corner_val > outer_med + 1.6 && corner_z > 6.5 {
        candidate_peaks.push((corner_z, 0, 0));
    }

    candidate_peaks.sort_by(|a, b| b.0.total_cmp(&a.0));

    let min_sep = (n as isize / 28).max(4);
    let mut fft_peak_coords: Vec<(usize, usize)> = Vec::new();
    let mut max_peak_z = 0.0f32;
    for (z, px, py) in candidate_peaks {
        let too_close = fft_peak_coords.iter().any(|&(ex, ey)| {
            (ex as isize - px as isize).abs() < min_sep && (ey as isize - py as isize).abs() < min_sep
        });
        if too_close {
            continue;
        }
        if z > max_peak_z {
            max_peak_z = z;
        }
        fft_peak_coords.push((px, py));
        if fft_peak_coords.len() >= 8 {
            break;
        }
    }

    // Radial mid-to-high frequency roll-off ratio
    let r_mid_lo = (half as f32 * 0.22) as usize;
    let r_mid_hi = (half as f32 * 0.50) as usize;
    let r_high_lo = (half as f32 * 0.65) as usize;
    let r_high_hi = (half as f32 * 0.92) as usize;

    let avg_ring = |lo: usize, hi: usize| -> f32 {
        let mut s = 0.0f32;
        let mut c = 0usize;
        for r in lo..=hi.min(max_ring - 1) {
            if ring_bins[r].len() >= 8 {
                s += ring_median[r];
                c += 1;
            }
        }
        if c > 0 { s / c as f32 } else { 0.0 }
    };
    let mid_energy = avg_ring(r_mid_lo, r_mid_hi);
    let high_energy = avg_ring(r_high_lo, r_high_hi);
    let high_freq_dropoff_ratio = if high_energy > 0.05 {
        mid_energy / high_energy
    } else {
        1.0
    };

    // Convert spikes + roll-off to spectral score (0..=100)
    let spike_score = if fft_peak_coords.is_empty() {
        0.0
    } else {
        let count_factor = (fft_peak_coords.len() as f32 * 14.0).min(56.0);
        let z_factor = ((max_peak_z - 5.0) * 4.5).clamp(0.0, 38.0);
        (count_factor + z_factor).clamp(0.0, 94.0)
    };

    // Roll-off only contributes mildly on non-graphic natural-like images with real mid-frequency texture
    let rolloff_score = if !is_graphic && mid_energy > 1.2 && high_freq_dropoff_ratio > 2.35 {
        ((high_freq_dropoff_ratio - 2.35) * 14.0).clamp(0.0, 22.0)
    } else {
        0.0
    };

    let score = (spike_score + rolloff_score).clamp(0.0, 100.0);

    SpectralFftResult {
        fft_size: n,
        fft_log_magnitude,
        fft_peak_coords,
        score,
        max_peak_z,
        high_freq_dropoff_ratio,
    }
}

// ---------------------------------------------------------------------------
// 3. Graphic Guard, High-Pass Noise Residual & Patch Consistency
// ---------------------------------------------------------------------------

struct SpatialForensicsResult {
    is_graphic_or_low_color: bool,
    noise_residual_score: f32,
    patch_consistency_score: f32,
    patch_grid_w: usize,
    patch_grid_h: usize,
    patch_scores: Vec<f32>,
    mean_residual: f32,
    mean_rgb_corr: f32,
    patch_cv: f32,
    ultra_smooth_ratio: f32,
}

fn check_graphic_or_low_color(
    ihdr: Option<&IhdrInfo>,
    buf: &RgbaImageBuffer,
) -> (bool, usize, f32) {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let is_indexed = ihdr.is_some_and(|i| i.color_type == ColorType::Indexed);
    let is_tiny = w < 128 || h < 128;

    let step = ((w.max(h)) / 128).max(1);
    let mut colors: HashSet<u32> = HashSet::with_capacity(256);
    let mut total_sampled = 0usize;
    let mut transparent_sampled = 0usize;

    let mut y = 0usize;
    while y < h {
        let mut x = 0usize;
        while x < w {
            let off = (y * w + x) * 4;
            if off + 4 <= buf.pixels.len() {
                let r = buf.pixels[off];
                let g = buf.pixels[off + 1];
                let b = buf.pixels[off + 2];
                let a = buf.pixels[off + 3];
                total_sampled += 1;
                if a < 245 {
                    transparent_sampled += 1;
                }
                if colors.len() < 128 {
                    let key = ((r as u32) << 16) | ((g as u32) << 8) | (b as u32);
                    colors.insert(key);
                }
            }
            x += step;
        }
        y += step;
    }

    let unique_colors = colors.len();
    let transparent_ratio = if total_sampled > 0 {
        transparent_sampled as f32 / total_sampled as f32
    } else {
        0.0
    };

    let is_graphic = is_indexed || is_tiny || unique_colors < 64 || transparent_ratio > 0.15;
    (is_graphic, unique_colors, transparent_ratio)
}

#[derive(Default)]
struct PatchAccum {
    count: usize,
    sum_res: f64,
    sum_res_sq: f64,
    ultra_smooth: usize,
    sum_rg: f64,
    sum_r2: f64,
    sum_g2: f64,
    sum_gb: f64,
    sum_b2: f64,
}

fn analyze_noise_and_patches(
    ihdr: Option<&IhdrInfo>,
    buf: &RgbaImageBuffer,
) -> SpatialForensicsResult {
    let w = buf.width as usize;
    let h = buf.height as usize;

    if w < 8 || h < 8 || buf.pixels.len() < w * h * 4 {
        return SpatialForensicsResult {
            is_graphic_or_low_color: true,
            noise_residual_score: 0.0,
            patch_consistency_score: 0.0,
            patch_grid_w: 4,
            patch_grid_h: 4,
            patch_scores: vec![0.0; 16],
            mean_residual: 0.0,
            mean_rgb_corr: 0.0,
            patch_cv: 0.0,
            ultra_smooth_ratio: 1.0,
        };
    }

    let (mut is_graphic, _unique_colors, _trans_ratio) = check_graphic_or_low_color(ihdr, buf);

    let grid_w = (w / 16).clamp(4, 24);
    let grid_h = (h / 16).clamp(4, 24);
    let mut patches: Vec<PatchAccum> = (0..grid_w * grid_h).map(|_| PatchAccum::default()).collect();

    // Stride 2 for very large images (> 1.2M pixels) so runtime remains well under 30ms
    let step = if w * h > 1_200_000 { 2 } else { 1 };
    let px = &buf.pixels;

    let mut total_count = 0usize;
    let mut total_zero_res = 0usize;
    let mut total_ultra_smooth = 0usize;
    let mut total_res_sum = 0.0f64;

    let mut y = 1usize;
    while y + 1 < h {
        let gy = ((y * grid_h) / h).min(grid_h - 1);
        let row_up = (y - 1) * w;
        let row_cur = y * w;
        let row_dn = (y + 1) * w;

        let mut x = 1usize;
        while x + 1 < w {
            let idx = (row_cur + x) * 4;
            if px[idx + 3] >= 200 {
                let l_idx = (row_cur + x - 1) * 4;
                let r_idx = (row_cur + x + 1) * 4;
                let u_idx = (row_up + x) * 4;
                let d_idx = (row_dn + x) * 4;

                let lap_r = (4 * px[idx] as i32
                    - px[l_idx] as i32
                    - px[r_idx] as i32
                    - px[u_idx] as i32
                    - px[d_idx] as i32) as f64
                    * 0.25;
                let lap_g = (4 * px[idx + 1] as i32
                    - px[l_idx + 1] as i32
                    - px[r_idx + 1] as i32
                    - px[u_idx + 1] as i32
                    - px[d_idx + 1] as i32) as f64
                    * 0.25;
                let lap_b = (4 * px[idx + 2] as i32
                    - px[l_idx + 2] as i32
                    - px[r_idx + 2] as i32
                    - px[u_idx + 2] as i32
                    - px[d_idx + 2] as i32) as f64
                    * 0.25;

                let res = (lap_r.abs() + lap_g.abs() + lap_b.abs()) / 3.0;
                total_count += 1;
                total_res_sum += res;
                if res < 0.05 {
                    total_zero_res += 1;
                }
                if res < 0.75 {
                    total_ultra_smooth += 1;
                }

                let gx = ((x * grid_w) / w).min(grid_w - 1);
                let acc = &mut patches[gy * grid_w + gx];
                acc.count += 1;
                acc.sum_res += res;
                acc.sum_res_sq += res * res;
                if res < 0.75 {
                    acc.ultra_smooth += 1;
                }
                acc.sum_rg += lap_r * lap_g;
                acc.sum_r2 += lap_r * lap_r;
                acc.sum_g2 += lap_g * lap_g;
                acc.sum_gb += lap_g * lap_b;
                acc.sum_b2 += lap_b * lap_b;
            }
            x += step;
        }
        y += step;
    }

    if total_count < 64 {
        return SpatialForensicsResult {
            is_graphic_or_low_color: true,
            noise_residual_score: 0.0,
            patch_consistency_score: 0.0,
            patch_grid_w: grid_w,
            patch_grid_h: grid_h,
            patch_scores: vec![0.0; grid_w * grid_h],
            mean_residual: 0.0,
            mean_rgb_corr: 0.0,
            patch_cv: 0.0,
            ultra_smooth_ratio: 1.0,
        };
    }

    let zero_ratio = total_zero_res as f32 / total_count as f32;
    let ultra_smooth_ratio = total_ultra_smooth as f32 / total_count as f32;
    let mean_residual = (total_res_sum / total_count as f64) as f32;

    // Flat UI / vector graphics / screenshots have overwhelmingly exact-zero Laplacian
    if zero_ratio > 0.68 {
        is_graphic = true;
    }

    // Per-patch stats
    let mut patch_means: Vec<Option<f32>> = Vec::with_capacity(patches.len());
    let mut patch_corrs: Vec<Option<f32>> = Vec::with_capacity(patches.len());
    let mut patch_smooth_ratios: Vec<f32> = Vec::with_capacity(patches.len());
    let mut active_means: Vec<f32> = Vec::new();
    let mut corr_sum = 0.0f32;
    let mut corr_cnt = 0usize;

    for acc in &patches {
        if acc.count < 16 {
            patch_means.push(None);
            patch_corrs.push(None);
            patch_smooth_ratios.push(0.0);
            continue;
        }
        let m = (acc.sum_res / acc.count as f64) as f32;
        let smooth_r = acc.ultra_smooth as f32 / acc.count as f32;
        patch_means.push(Some(m));
        patch_smooth_ratios.push(smooth_r);
        active_means.push(m);

        let denom_rg = (acc.sum_r2 * acc.sum_g2).sqrt();
        let denom_gb = (acc.sum_g2 * acc.sum_b2).sqrt();
        let corr = if denom_rg > 1e-3 && denom_gb > 1e-3 {
            let c1 = (acc.sum_rg / denom_rg).clamp(-1.0, 1.0);
            let c2 = (acc.sum_gb / denom_gb).clamp(-1.0, 1.0);
            Some(((c1 + c2) * 0.5) as f32)
        } else {
            None
        };
        if let Some(c) = corr {
            corr_sum += c;
            corr_cnt += 1;
        }
        patch_corrs.push(corr);
    }

    let mean_rgb_corr = if corr_cnt > 0 {
        corr_sum / corr_cnt as f32
    } else {
        0.0
    };

    let mut sorted_means = active_means.clone();
    let med_patch_res = median_of_slice(&mut sorted_means);
    let mut devs: Vec<f32> = active_means
        .iter()
        .map(|&m| (m - med_patch_res).abs())
        .collect();
    let mad_patch_res = median_of_slice(&mut devs).max(0.45);

    let mean_of_means = if !active_means.is_empty() {
        active_means.iter().sum::<f32>() / active_means.len() as f32
    } else {
        0.0
    };
    let std_of_means = if active_means.len() > 1 {
        let var = active_means
            .iter()
            .map(|&m| (m - mean_of_means).powi(2))
            .sum::<f32>()
            / active_means.len() as f32;
        var.sqrt()
    } else {
        0.0
    };
    let patch_cv = if mean_of_means > 0.25 {
        std_of_means / mean_of_means
    } else {
        0.0
    };

    // Build per-patch anomaly heatmap scores (0.0..=1.0)
    let mut patch_scores = vec![0.0f32; patches.len()];
    let mut anomalous_patches = 0usize;
    for i in 0..patches.len() {
        let Some(m) = patch_means[i] else {
            continue;
        };
        let z_dev = (m - med_patch_res).abs() / mad_patch_res;
        let dev_term = ((z_dev - 1.2) / 4.2).clamp(0.0, 1.0);

        let corr_term = match patch_corrs[i] {
            Some(c) if c > 0.88 && m > 0.6 => ((c - 0.88) / 0.11).clamp(0.0, 1.0) * 0.55,
            _ => 0.0,
        };

        // Waxy over-smooth patch embedded inside a textured image
        let waxy_term = if med_patch_res > 2.0 && patch_smooth_ratios[i] > 0.78 {
            ((patch_smooth_ratios[i] - 0.78) / 0.22).clamp(0.0, 1.0) * 0.50
        } else {
            0.0
        };

        let mut score = (dev_term * 0.65 + corr_term + waxy_term).clamp(0.0, 1.0);
        if is_graphic {
            score *= 0.35;
        }
        if score > 0.52 {
            anomalous_patches += 1;
        }
        patch_scores[i] = score;
    }

    // Global noise residual score (0..=100)
    let mut noise_score = 0.0f32;
    // Extremely high synchronized RGB noise correlation (> 0.93) on textured images
    if mean_residual > 0.9 && mean_rgb_corr > 0.91 {
        noise_score += ((mean_rgb_corr - 0.91) * 520.0).clamp(0.0, 48.0);
    }
    // Diffusion waxy smoothness on photographic-looking (non-graphic) images
    if !is_graphic && mean_residual > 0.35 && mean_residual < 2.2 && ultra_smooth_ratio > 0.55 {
        noise_score += ((ultra_smooth_ratio - 0.55) * 95.0).clamp(0.0, 32.0);
    }
    // Excessive uniform high-frequency synthetic grid/ringing
    if !is_graphic && mean_residual > 14.0 && patch_cv < 0.28 {
        noise_score += ((mean_residual - 14.0) * 2.2).clamp(0.0, 42.0);
    }

    // Global patch consistency score (0..=100)
    let anomalous_ratio = if !active_means.is_empty() {
        anomalous_patches as f32 / active_means.len() as f32
    } else {
        0.0
    };
    let mut patch_consistency_score = 0.0f32;
    if !is_graphic {
        if patch_cv > 0.85 {
            patch_consistency_score += ((patch_cv - 0.85) * 40.0).clamp(0.0, 45.0);
        }
        if anomalous_ratio > 0.14 {
            patch_consistency_score += ((anomalous_ratio - 0.14) * 140.0).clamp(0.0, 42.0);
        }
    }

    if is_graphic {
        noise_score *= 0.22;
        patch_consistency_score *= 0.22;
    }

    SpatialForensicsResult {
        is_graphic_or_low_color: is_graphic,
        noise_residual_score: noise_score.clamp(0.0, 100.0),
        patch_consistency_score: patch_consistency_score.clamp(0.0, 100.0),
        patch_grid_w: grid_w,
        patch_grid_h: grid_h,
        patch_scores,
        mean_residual,
        mean_rgb_corr,
        patch_cv,
        ultra_smooth_ratio,
    }
}

// ---------------------------------------------------------------------------
// 4. Camera EXIF Counter-Evidence & Resolution/Codec Fingerprints
// ---------------------------------------------------------------------------

struct CodecExifResult {
    codec_fingerprint_score: f32,
    exif_counter_delta: f32,
    evidence: Vec<AiEvidenceItem>,
}

fn is_ai_native_dimension(w: u32, h: u32) -> bool {
    let pair = (w.min(h), w.max(h));
    AI_NATIVE_DIMS.contains(&pair)
}

fn evaluate_camera_exif_tags(
    tags: &[ExifTag],
    container_zh: &str,
    container_en: &str,
    chunk_index: Option<usize>,
) -> Option<(f32, AiEvidenceItem)> {
    let software_mentions_ai = tags.iter().any(|t| {
        let v = t.value.to_ascii_lowercase();
        (t.tag_id == 0x0131 || t.name.eq_ignore_ascii_case("Software"))
            && (v.contains("ai ")
                || v.contains(" ai")
                || v.contains("novelai")
                || v.contains("comfyui")
                || v.contains("midjourney")
                || v.contains("stable diffusion")
                || v.contains("firefly")
                || v.contains("dall-e")
                || v.contains("openai")
                || v.contains("dreamina")
                || v.contains("doubao")
                || v.contains("kling")
                || v.contains("wanxiang")
                || v.contains("hunyuan")
                || v.contains("virtual"))
    });

    let model_looks_virtual = tags.iter().any(|t| {
        let v = t.value.to_ascii_lowercase();
        (t.tag_id == 0x010F || t.tag_id == 0x0110)
            && (v.contains("virtual") || v.contains("lovelycam") || v.contains("ai "))
    });

    let mut camera_tags_found: Vec<String> = Vec::new();
    let mut has_exposure_tag = false;
    for tag in tags {
        match tag.tag_id {
            0x010F => camera_tags_found.push(format!("Make: {}", sanitize_snippet(&tag.value, 32))),
            0x0110 => camera_tags_found.push(format!("Model: {}", sanitize_snippet(&tag.value, 32))),
            0x829A => {
                has_exposure_tag = true;
                camera_tags_found.push(format!("Exposure: {}", sanitize_snippet(&tag.value, 20)));
            }
            0x829D => {
                has_exposure_tag = true;
                camera_tags_found.push(format!("FNumber: {}", sanitize_snippet(&tag.value, 20)));
            }
            0x8827 => {
                has_exposure_tag = true;
                camera_tags_found.push(format!("ISO: {}", sanitize_snippet(&tag.value, 16)));
            }
            0x920A => {
                has_exposure_tag = true;
                camera_tags_found.push(format!("FocalLength: {}", sanitize_snippet(&tag.value, 20)));
            }
            0xA434 => {
                has_exposure_tag = true;
                camera_tags_found.push(format!("Lens: {}", sanitize_snippet(&tag.value, 32)));
            }
            _ => {
                let n = tag.name.as_str();
                if matches!(
                    n,
                    "Make" | "Model" | "ExposureTime" | "FNumber" | "ISO" | "FocalLength" | "LensModel"
                ) {
                    if matches!(n, "ExposureTime" | "FNumber" | "ISO" | "FocalLength" | "LensModel") {
                        has_exposure_tag = true;
                    }
                    camera_tags_found.push(format!("{n}: {}", sanitize_snippet(&tag.value, 28)));
                }
            }
        }
    }

    if !camera_tags_found.is_empty() && !software_mentions_ai && !model_looks_virtual {
        let exif_counter_delta = if has_exposure_tag { -24.0 } else { -14.0 };
        let preview: String = camera_tags_found
            .iter()
            .take(4)
            .cloned()
            .collect::<Vec<_>>()
            .join(" · ");

        let item = AiEvidenceItem {
            kind: AiEvidenceKind::CameraExif,
            strength: AiEvidenceStrength::CounterEvidence,
            score_delta: exif_counter_delta,
            title_zh: "检测到真实相机 EXIF 拍摄信息（反向佐证）".to_string(),
            title_en: "Camera EXIF shooting metadata found (counter-evidence)".to_string(),
            detail_zh: format!("{container_zh} 包含相机/曝光字段：{preview}。"),
            detail_en: format!("{container_en} contains camera/exposure tags: {preview}."),
            explain_zh: "完整的机身型号、镜头与曝光参数常见于实体相机或手机实拍原图，会降低统计特征对 AI 的怀疑权重（但若存在硬证据仍以硬证据为准）。".to_string(),
            explain_en: "Hardware make, model, lens, and exposure tags are typical of real camera captures and lower statistical AI suspicion unless overridden by hard provenance.".to_string(),
            chunk_index,
        };
        Some((exif_counter_delta, item))
    } else {
        None
    }
}

fn analyze_codec_and_exif(
    doc: &PngDocument,
    ihdr: Option<&IhdrInfo>,
    is_graphic: bool,
) -> CodecExifResult {
    let mut evidence = Vec::new();
    let mut exif_counter_delta = 0.0f32;
    let mut has_real_camera_exif = false;

    // 1. Camera EXIF counter-evidence
    if let Some(exif) = parse_exif_info(doc) {
        let exif_chunk_idx = doc
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::EXIF);

        if let Some((delta, item)) = evaluate_camera_exif_tags(
            &exif.tags,
            "eXIf 数据块",
            "eXIf chunk",
            exif_chunk_idx,
        ) {
            has_real_camera_exif = true;
            exif_counter_delta = delta;
            evidence.push(item);
        }
    }

    // 2. Resolution & bare-PNG codec fingerprint (never standalone decisive)
    let mut codec_score = 0.0f32;
    if let Some(info) = ihdr {
        let is_apng = doc.first_chunk(ChunkType::ACTL).is_some();
        let ai_dim = is_ai_native_dimension(info.width, info.height);
        let bare_png = doc.first_chunk(ChunkType::EXIF).is_none()
            && doc.first_chunk(ChunkType::ICCP).is_none()
            && doc.first_chunk(ChunkType::PHYS).is_none()
            && doc.first_chunk(ChunkType::TIME).is_none();

        if ai_dim && !has_real_camera_exif && !is_graphic && !is_apng {
            codec_score = if bare_png { 48.0 } else { 32.0 };
            let strength = if bare_png {
                AiEvidenceStrength::Moderate
            } else {
                AiEvidenceStrength::Weak
            };
            evidence.push(AiEvidenceItem {
                kind: AiEvidenceKind::ResolutionCodec,
                strength,
                score_delta: if bare_png { 10.0 } else { 6.0 },
                title_zh: format!("分辨率 {}x{} 命中常见 AI 原生尺寸", info.width, info.height),
                title_en: format!("Dimensions {}x{} match common AI native size", info.width, info.height),
                detail_zh: if bare_png {
                    format!(
                        "图像尺寸为 {}x{} 且未携带相机 EXIF、ICC 或物理 DPI 块，符合常见扩散模型默认导出结构。",
                        info.width, info.height
                    )
                } else {
                    format!(
                        "图像尺寸为 {}x{}，与常见扩散模型原生分辨率一致，仅作辅助参考。",
                        info.width, info.height
                    )
                },
                detail_en: if bare_png {
                    format!(
                        "Resolution is {}x{} with no EXIF, ICC, or pHYs chunks, matching typical diffusion-pipeline PNG exports.",
                        info.width, info.height
                    )
                } else {
                    format!(
                        "Resolution {}x{} matches a common AI diffusion aspect/size; treated as a mild supporting hint only.",
                        info.width, info.height
                    )
                },
                explain_zh: "扩散模型常以 64 像素倍数的固定分辨率出图，但人工裁剪或设计图也可能使用相同尺寸，因此仅作弱辅助线索。".to_string(),
                explain_en: "Diffusion models often generate at fixed multiples of 64 pixels, though cropped photos or designs can share those dimensions, so this is only a mild clue.".to_string(),
                chunk_index: doc
                    .chunks
                    .iter()
                    .position(|c| c.chunk_type == ChunkType::IHDR),
            });
        }
    }

    CodecExifResult {
        codec_fingerprint_score: codec_score,
        exif_counter_delta,
        evidence,
    }
}

// ---------------------------------------------------------------------------
// 4b. Multi-Format Native Container Scanners (JPEG / WebP / GIF / TIFF / BMP)
// ---------------------------------------------------------------------------

#[derive(Default)]
struct GenericContainerMetadata {
    exif_tags: Vec<ExifTag>,
    xmp_packets: Vec<String>,
    jumbf_c2pa_payloads: Vec<(String, Vec<u8>)>,
    text_comments: Vec<(String, String)>,
    has_icc_profile: bool,
}

fn bytes_contains_ascii_ci(haystack: &[u8], needle_lower: &[u8]) -> bool {
    if needle_lower.is_empty() || haystack.len() < needle_lower.len() {
        return false;
    }
    haystack
        .windows(needle_lower.len())
        .any(|w| w.iter().zip(needle_lower).all(|(&a, &b)| a.to_ascii_lowercase() == b))
}

fn decode_utf8_or_latin1(bytes: &[u8]) -> String {
    let trimmed = bytes.strip_suffix(b"\0").unwrap_or(bytes);
    match std::str::from_utf8(trimmed) {
        Ok(s) => s.to_owned(),
        Err(_) => String::from_utf8_lossy(trimmed).into_owned(),
    }
}

fn extract_readable_utf8_runs(bytes: &[u8]) -> String {
    let mut out = String::new();
    let mut cur = String::new();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let b = bytes[pos];
        if (0x20..=0x7E).contains(&b) || b == b'\n' || b == b'\r' || b == b'\t' {
            cur.push(b as char);
            pos += 1;
            continue;
        }
        if b >= 0xC2 {
            // Attempt to decode a valid UTF-8 character (preserves CJK / UTF-8 JSON inside binary containers)
            let max_len = (bytes.len() - pos).min(4);
            let mut decoded_ch = None;
            for len in 2..=max_len {
                if let Ok(s) = std::str::from_utf8(&bytes[pos..pos + len]) {
                    if let Some(ch) = s.chars().next() {
                        if !ch.is_control() {
                            decoded_ch = Some((ch, len));
                        }
                    }
                    break;
                }
            }
            if let Some((ch, len)) = decoded_ch {
                cur.push(ch);
                pos += len;
                continue;
            }
        }
        if cur.chars().count() >= 4 {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(cur.trim());
        }
        cur.clear();
        pos += 1;
    }
    if cur.chars().count() >= 4 {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(cur.trim());
    }
    out
}

fn read_u16_e(bytes: &[u8], off: usize, le: bool) -> Option<u16> {
    let s = bytes.get(off..off.checked_add(2)?)?;
    Some(if le {
        u16::from_le_bytes([s[0], s[1]])
    } else {
        u16::from_be_bytes([s[0], s[1]])
    })
}

fn read_u32_e(bytes: &[u8], off: usize, le: bool) -> Option<u32> {
    let s = bytes.get(off..off.checked_add(4)?)?;
    Some(if le {
        u32::from_le_bytes([s[0], s[1], s[2], s[3]])
    } else {
        u32::from_be_bytes([s[0], s[1], s[2], s[3]])
    })
}

fn generic_exif_tag_name(tag_id: u16) -> String {
    match tag_id {
        0x010E => "ImageDescription".to_string(),
        0x010F => "Make".to_string(),
        0x0110 => "Model".to_string(),
        0x0131 => "Software".to_string(),
        0x0132 => "DateTime".to_string(),
        0x013B => "Artist".to_string(),
        0x8298 => "Copyright".to_string(),
        0x829A => "ExposureTime".to_string(),
        0x829D => "FNumber".to_string(),
        0x8827 => "ISO".to_string(),
        0x920A => "FocalLength".to_string(),
        0x9286 => "UserComment".to_string(),
        0xA434 => "LensModel".to_string(),
        other => format!("Tag 0x{other:04X}"),
    }
}

fn decode_exif_user_comment(slice: &[u8], tiff_le: bool) -> Option<String> {
    if let Some(rest) = slice.strip_prefix(b"ASCII\0\0\0") {
        let trimmed = rest.split(|&b| b == 0).next().unwrap_or(rest);
        let text = decode_utf8_or_latin1(trimmed).trim().to_owned();
        return (!text.is_empty()).then_some(text);
    }
    if let Some(rest) = slice.strip_prefix(b"UNICODE\0") {
        let (body, use_le) = if let Some(b) = rest.strip_prefix(&[0xFF, 0xFE]) {
            (b, true)
        } else if let Some(b) = rest.strip_prefix(&[0xFE, 0xFF]) {
            (b, false)
        } else {
            // Heuristic: count printable ASCII code units in BE vs LE
            let mut be_ascii = 0usize;
            let mut le_ascii = 0usize;
            for pair in rest.chunks_exact(2).take(128) {
                let be = u16::from_be_bytes([pair[0], pair[1]]);
                let le = u16::from_le_bytes([pair[0], pair[1]]);
                if (0x0020..=0x007E).contains(&be) || be == 0x000A || be == 0x000D {
                    be_ascii += 1;
                }
                if (0x0020..=0x007E).contains(&le) || le == 0x000A || le == 0x000D {
                    le_ascii += 1;
                }
            }
            let le = if le_ascii > be_ascii {
                true
            } else if be_ascii > le_ascii {
                false
            } else {
                tiff_le
            };
            (rest, le)
        };
        let mut units = Vec::with_capacity(body.len() / 2);
        for pair in body.chunks_exact(2) {
            let u = if use_le {
                u16::from_le_bytes([pair[0], pair[1]])
            } else {
                u16::from_be_bytes([pair[0], pair[1]])
            };
            if u == 0 {
                break;
            }
            units.push(u);
        }
        let text = String::from_utf16_lossy(&units).trim().to_owned();
        return (!text.is_empty()).then_some(text);
    }
    if let Ok(s) = std::str::from_utf8(slice) {
        let cleaned = s.trim_matches('\0').trim().to_owned();
        if !cleaned.is_empty() {
            return Some(cleaned);
        }
    }
    let fallback = extract_readable_utf8_runs(slice);
    let trimmed = fallback.trim().to_owned();
    (!trimmed.is_empty()).then_some(trimmed)
}

fn parse_raw_tiff_ifd(
    tiff: &[u8],
    ifd_offset: usize,
    le: bool,
    meta: &mut GenericContainerMetadata,
    visited: &mut HashSet<usize>,
    depth: u8,
) {
    if depth > 2 || !visited.insert(ifd_offset) || ifd_offset + 2 > tiff.len() {
        return;
    }
    let Some(entry_count) = read_u16_e(tiff, ifd_offset, le) else {
        return;
    };
    let count = (entry_count as usize).min(128);
    let mut sub_ifds: Vec<usize> = Vec::new();

    for i in 0..count {
        let entry_off = ifd_offset + 2 + i * 12;
        if entry_off + 12 > tiff.len() {
            break;
        }
        let Some(tag_id) = read_u16_e(tiff, entry_off, le) else {
            break;
        };
        let Some(field_type) = read_u16_e(tiff, entry_off + 2, le) else {
            break;
        };
        let Some(val_count) = read_u32_e(tiff, entry_off + 4, le) else {
            break;
        };
        let val_field_off = entry_off + 8;

        if tag_id == 0x8769 {
            if let Some(sub_off) = read_u32_e(tiff, val_field_off, le) {
                sub_ifds.push(sub_off as usize);
            }
            continue;
        }
        if tag_id == 0x8773 {
            meta.has_icc_profile = true;
            continue;
        }
        if tag_id == 0x02BC && matches!(field_type, 1 | 2 | 7) {
            let len = (val_count as usize).min(512 * 1024);
            let slice_opt = if len <= 4 {
                tiff.get(val_field_off..val_field_off + len)
            } else {
                read_u32_e(tiff, val_field_off, le).and_then(|off| {
                    let start = off as usize;
                    let end = start.checked_add(len)?;
                    tiff.get(start..end)
                })
            };
            if let Some(raw_xmp) = slice_opt {
                let s = decode_utf8_or_latin1(raw_xmp).trim_matches('\0').trim().to_owned();
                if !s.is_empty() {
                    meta.xmp_packets.push(s);
                }
            }
            continue;
        }

        let value_str = match field_type {
            // ASCII (type 2)
            2 => {
                let len = (val_count as usize).min(64 * 1024);
                let slice_opt = if len <= 4 {
                    tiff.get(val_field_off..val_field_off + len)
                } else {
                    read_u32_e(tiff, val_field_off, le).and_then(|off| {
                        let start = off as usize;
                        let end = start.checked_add(len)?;
                        tiff.get(start..end)
                    })
                };
                slice_opt.map(|s| {
                    let trimmed = s.split(|&b| b == 0).next().unwrap_or(s);
                    String::from_utf8_lossy(trimmed).trim().to_owned()
                })
            }
            // SHORT (type 3)
            3 => read_u16_e(tiff, val_field_off, le).map(|v| v.to_string()),
            // LONG (type 4)
            4 => read_u32_e(tiff, val_field_off, le).map(|v| v.to_string()),
            // RATIONAL (type 5)
            5 => read_u32_e(tiff, val_field_off, le).and_then(|off| {
                let base = off as usize;
                let num = read_u32_e(tiff, base, le)?;
                let den = read_u32_e(tiff, base.checked_add(4)?, le)?;
                if den == 0 {
                    Some(format!("{num}/0"))
                } else if num % den == 0 {
                    Some(format!("{}", num / den))
                } else {
                    Some(format!("{num}/{den}"))
                }
            }),
            // UNDEFINED (type 7) - UserComment etc.
            7 => {
                let len = (val_count as usize).min(64 * 1024);
                let slice_opt = if len <= 4 {
                    tiff.get(val_field_off..val_field_off + len)
                } else {
                    read_u32_e(tiff, val_field_off, le).and_then(|off| {
                        let start = off as usize;
                        let end = start.checked_add(len)?;
                        tiff.get(start..end)
                    })
                };
                slice_opt.and_then(|s| decode_exif_user_comment(s, le))
            }
            _ => None,
        };

        if let Some(val) = value_str {
            if !val.is_empty() {
                meta.exif_tags.push(ExifTag {
                    tag_id,
                    name: generic_exif_tag_name(tag_id),
                    value: val,
                });
            }
        }
    }

    for sub_off in sub_ifds {
        parse_raw_tiff_ifd(tiff, sub_off, le, meta, visited, depth + 1);
    }
}

fn parse_raw_exif_block(raw: &[u8], meta: &mut GenericContainerMetadata) {
    let tiff = raw.strip_prefix(b"Exif\0\0").unwrap_or(raw);
    if tiff.len() < 8 {
        return;
    }
    let le = match &tiff[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return,
    };
    if read_u16_e(tiff, 2, le) != Some(42) {
        return;
    }
    if let Some(ifd0) = read_u32_e(tiff, 4, le) {
        let mut visited = HashSet::new();
        parse_raw_tiff_ifd(tiff, ifd0 as usize, le, meta, &mut visited, 0);
    }
}

fn scan_jpeg_metadata(raw_bytes: &[u8]) -> GenericContainerMetadata {
    let mut meta = GenericContainerMetadata::default();
    if raw_bytes.len() < 4 || raw_bytes[0] != 0xFF || raw_bytes[1] != 0xD8 {
        return meta;
    }

    let mut pos = 2usize;
    let len = raw_bytes.len();
    while pos < len {
        if raw_bytes[pos] != 0xFF {
            break;
        }
        while pos < len && raw_bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= len {
            break;
        }
        let marker = raw_bytes[pos];
        pos += 1;

        // EOI (0xD9) or Start of Scan (0xDA): stop cleanly before entropy-coded image stream
        if marker == 0xD9 || marker == 0xDA {
            break;
        }
        // Standalone markers without length field
        if marker == 0x00 || marker == 0x01 || (0xD0..=0xD8).contains(&marker) {
            continue;
        }
        if pos + 2 > len {
            break;
        }
        let seg_len = u16::from_be_bytes([raw_bytes[pos], raw_bytes[pos + 1]]) as usize;
        if seg_len < 2 {
            break;
        }
        let payload_start = pos + 2;
        let payload_end = pos.saturating_add(seg_len).min(len);
        let payload = &raw_bytes[payload_start..payload_end];
        pos = payload_end;

        match marker {
            // APP1: EXIF or Adobe XMP / Extended XMP
            0xE1 => {
                if payload.starts_with(b"Exif\0\0") {
                    parse_raw_exif_block(payload, &mut meta);
                } else if let Some(xmp_raw) = payload.strip_prefix(b"http://ns.adobe.com/xap/1.0/\0") {
                    let s = decode_utf8_or_latin1(xmp_raw).trim_matches('\0').trim().to_owned();
                    if !s.is_empty() {
                        meta.xmp_packets.push(s);
                    }
                } else if let Some(ext_raw) =
                    payload.strip_prefix(b"http://ns.adobe.com/xmp/extension/\0")
                {
                    if ext_raw.len() > 40 {
                        let s = decode_utf8_or_latin1(&ext_raw[40..])
                            .trim_matches('\0')
                            .trim()
                            .to_owned();
                        if !s.is_empty() {
                            meta.xmp_packets.push(s);
                        }
                    }
                }
            }
            // APP2: ICC Profile
            0xE2 => {
                if payload.starts_with(b"ICC_PROFILE\0") {
                    meta.has_icc_profile = true;
                }
            }
            // APP11: JPEG XT / C2PA JUMBF container
            0xEB => {
                if payload.starts_with(b"JP")
                    || bytes_contains_ascii_ci(payload, b"jumb")
                    || bytes_contains_ascii_ci(payload, b"c2pa")
                    || bytes_contains_ascii_ci(payload, b"trainedalgorithmicmedia")
                {
                    meta.jumbf_c2pa_payloads
                        .push(("JPEG APP11 JUMBF".to_string(), payload.to_vec()));
                }
            }
            // APP13: IPTC / Photoshop IRB
            0xED => {
                let text = extract_readable_utf8_runs(payload);
                if !text.trim().is_empty() {
                    meta.text_comments
                        .push(("JPEG APP13 IPTC".to_string(), text));
                }
            }
            // COM: JPEG Comment
            0xFE => {
                let text = decode_utf8_or_latin1(payload).trim_matches('\0').trim().to_owned();
                if !text.is_empty() {
                    meta.text_comments.push(("JPEG COM".to_string(), text));
                }
            }
            _ => {}
        }
    }

    meta
}

fn scan_webp_metadata(raw_bytes: &[u8]) -> GenericContainerMetadata {
    let mut meta = GenericContainerMetadata::default();
    if raw_bytes.len() < 12 || &raw_bytes[0..4] != b"RIFF" || &raw_bytes[8..12] != b"WEBP" {
        return meta;
    }

    let mut pos = 12usize;
    let len = raw_bytes.len();
    while pos + 8 <= len {
        let fourcc = &raw_bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes([
            raw_bytes[pos + 4],
            raw_bytes[pos + 5],
            raw_bytes[pos + 6],
            raw_bytes[pos + 7],
        ]) as usize;
        let data_start = pos + 8;
        let data_end = data_start.saturating_add(chunk_size).min(len);
        let payload = &raw_bytes[data_start..data_end];

        let padded_size = chunk_size.saturating_add(chunk_size & 1);
        let next_pos = data_start.saturating_add(padded_size);
        if next_pos <= pos {
            break;
        }
        pos = next_pos;

        match fourcc {
            b"EXIF" => parse_raw_exif_block(payload, &mut meta),
            b"XMP " => {
                let s = decode_utf8_or_latin1(payload).trim_matches('\0').trim().to_owned();
                if !s.is_empty() {
                    meta.xmp_packets.push(s);
                }
            }
            b"C2PA" | b"JUMB" | b"caBX" => {
                let tag = String::from_utf8_lossy(fourcc).into_owned();
                meta.jumbf_c2pa_payloads
                    .push((format!("WebP RIFF {tag}"), payload.to_vec()));
            }
            b"ICCP" => {
                meta.has_icc_profile = true;
            }
            b"AIGC" | b"TEXT" | b"CMNT" => {
                let tag = String::from_utf8_lossy(fourcc).into_owned();
                let s = decode_utf8_or_latin1(payload).trim_matches('\0').trim().to_owned();
                if !s.is_empty() {
                    meta.text_comments.push((format!("WebP RIFF {tag}"), s));
                }
            }
            _ => {}
        }
    }

    meta
}

fn read_gif_sub_blocks(bytes: &[u8], pos: &mut usize, max_bytes: usize) -> Vec<u8> {
    let mut out = Vec::new();
    while *pos < bytes.len() {
        let sub_len = bytes[*pos] as usize;
        *pos += 1;
        if sub_len == 0 {
            break;
        }
        let end = (*pos).saturating_add(sub_len).min(bytes.len());
        if out.len() < max_bytes {
            let take = (max_bytes - out.len()).min(end - *pos);
            out.extend_from_slice(&bytes[*pos..*pos + take]);
        }
        *pos = end;
    }
    out
}

fn scan_gif_metadata(raw_bytes: &[u8]) -> GenericContainerMetadata {
    let mut meta = GenericContainerMetadata::default();
    if raw_bytes.len() < 13
        || (!raw_bytes.starts_with(b"GIF87a") && !raw_bytes.starts_with(b"GIF89a"))
    {
        return meta;
    }

    let mut pos = 13usize;
    let packed = raw_bytes[10];
    if (packed & 0x80) != 0 {
        let gct_entries = 1usize << ((packed & 0x07) + 1);
        pos = pos.saturating_add(gct_entries * 3);
    }

    let len = raw_bytes.len();
    while pos < len {
        match raw_bytes[pos] {
            0x3B => break, // GIF Trailer
            0x21 => {
                // Extension Introducer
                if pos + 2 > len {
                    break;
                }
                let label = raw_bytes[pos + 1];
                pos += 2;
                if label == 0xFE {
                    // Comment Extension
                    let data = read_gif_sub_blocks(raw_bytes, &mut pos, 256 * 1024);
                    let text = decode_utf8_or_latin1(&data).trim_matches('\0').trim().to_owned();
                    if !text.is_empty() {
                        meta.text_comments.push(("GIF Comment".to_string(), text));
                    }
                } else if label == 0xFF {
                    // Application Extension (check for XMP DataXMP)
                    if pos < len {
                        let app_len = raw_bytes[pos] as usize;
                        pos += 1;
                        let app_end = pos.saturating_add(app_len).min(len);
                        let app_id = &raw_bytes[pos..app_end];
                        pos = app_end;
                        if app_id.starts_with(b"XMP DataXMP") {
                            let rest = &raw_bytes[pos..];
                            let xmp_text = extract_readable_utf8_runs(rest);
                            if xmp_text.contains("<x:xmpmeta") || xmp_text.contains("c2pa") {
                                meta.xmp_packets.push(xmp_text);
                            }
                            break;
                        } else {
                            let _ = read_gif_sub_blocks(raw_bytes, &mut pos, 0);
                        }
                    }
                } else {
                    let _ = read_gif_sub_blocks(raw_bytes, &mut pos, 0);
                }
            }
            0x2C => {
                // Image Descriptor
                if pos + 10 > len {
                    break;
                }
                let img_packed = raw_bytes[pos + 9];
                pos += 10;
                if (img_packed & 0x80) != 0 {
                    let lct_entries = 1usize << ((img_packed & 0x07) + 1);
                    pos = pos.saturating_add(lct_entries * 3);
                }
                if pos >= len {
                    break;
                }
                pos += 1; // LZW minimum code size
                let _ = read_gif_sub_blocks(raw_bytes, &mut pos, 0);
            }
            _ => break,
        }
    }

    meta
}

fn scan_tiff_metadata(raw_bytes: &[u8]) -> GenericContainerMetadata {
    let mut meta = GenericContainerMetadata::default();
    parse_raw_exif_block(raw_bytes, &mut meta);

    // Fallback: locate embedded XMP packet if not stored under standard tag 0x02BC
    if meta.xmp_packets.is_empty() {
        if let Some(start) = raw_bytes.windows(10).position(|w| w == b"<x:xmpmeta") {
            let tail = &raw_bytes[start..raw_bytes.len().min(start + 256 * 1024)];
            let end = tail
                .windows(12)
                .position(|w| w == b"</x:xmpmeta>")
                .map(|p| p + 12)
                .unwrap_or(tail.len());
            let s = decode_utf8_or_latin1(&tail[..end]);
            if !s.trim().is_empty() {
                meta.xmp_packets.push(s);
            }
        }
    }

    meta
}

fn parse_aigc_json_value(val: &serde_json::Value, trimmed_raw: &str, require_explicit_keys: bool) -> Option<NationalAigcInfo> {
    let root_obj = val.as_object()?;
    let target_obj = root_obj
        .iter()
        .find(|(k, v)| k.eq_ignore_ascii_case("AIGC") && v.is_object())
        .and_then(|(_, v)| v.as_object())
        .unwrap_or(root_obj);

    let label = json_field_as_string(target_obj, "Label");
    let content_producer = json_field_as_string(target_obj, "ContentProducer");
    let produce_id = json_field_as_string(target_obj, "ProduceID");

    let has_aigc_keys = content_producer.is_some()
        || produce_id.is_some()
        || root_obj.keys().any(|k| k.eq_ignore_ascii_case("AIGC"));

    if has_aigc_keys || (!require_explicit_keys && label.is_some()) {
        let raw_json =
            serde_json::to_string_pretty(val).unwrap_or_else(|_| trimmed_raw.to_owned());
        Some(NationalAigcInfo {
            label,
            content_producer,
            produce_id,
            raw_json,
            chunk_index: None,
        })
    } else {
        None
    }
}

fn extract_national_aigc_from_text(text: &str) -> Option<NationalAigcInfo> {
    let unescaped;
    let candidate = if text.contains("&quot;") {
        unescaped = text.replace("&quot;", "\"");
        unescaped.as_str()
    } else {
        text
    };
    let trimmed = candidate.trim();
    if trimmed.is_empty() {
        return None;
    }

    // 1. Direct JSON object
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        if let Some(info) = parse_aigc_json_value(&val, trimmed, true) {
            return Some(info);
        }
    }

    // 2. Scan embedded `{ ... }` JSON objects inside comments/XMP/IPTC (e.g. `AIGC{"Label":"1",...}`)
    let bytes = trimmed.as_bytes();
    let mut idx = 0usize;
    while idx < bytes.len() {
        if bytes[idx] == b'{' {
            let mut depth = 0i32;
            let mut in_str = false;
            let mut escape = false;
            let mut end_idx = None;
            for (rel, &b) in bytes[idx..].iter().enumerate() {
                if in_str {
                    if escape {
                        escape = false;
                    } else if b == b'\\' {
                        escape = true;
                    } else if b == b'"' {
                        in_str = false;
                    }
                    continue;
                }
                match b {
                    b'"' => in_str = true,
                    b'{' => depth += 1,
                    b'}' => {
                        depth -= 1;
                        if depth == 0 {
                            end_idx = Some(idx + rel + 1);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if let Some(end) = end_idx {
                let slice = &trimmed[idx..end];
                let slice_low = slice.to_ascii_lowercase();
                let prefix_is_aigc = trimmed[..idx]
                    .trim_end_matches(|c: char| c.is_whitespace() || c == ':' || c == '=')
                    .to_ascii_lowercase()
                    .ends_with("aigc");
                if slice_low.contains("contentproducer")
                    || slice_low.contains("produceid")
                    || slice_low.contains("\"aigc\"")
                    || (prefix_is_aigc && slice_low.contains("\"label\""))
                {
                    if let Ok(val) = serde_json::from_str::<serde_json::Value>(slice) {
                        if let Some(info) = parse_aigc_json_value(&val, slice, !prefix_is_aigc) {
                            return Some(info);
                        }
                    }
                }
                idx = end;
                continue;
            }
        }
        idx += 1;
    }

    None
}

fn parse_a1111_kv_into_info(raw: &str, info: &mut AiGenerationInfo) {
    let normalized = raw.replace("\r\n", "\n");
    let lines: Vec<&str> = normalized.lines().collect();
    let params_idx = lines.iter().rposition(|line| {
        let t = line.trim_start();
        t.starts_with("Steps:")
            || (t.contains("Sampler:") && t.contains("CFG scale:"))
            || (t.contains("Steps:") && t.contains("Seed:"))
    });
    let (body_lines, params_line) = match params_idx {
        Some(idx) => (&lines[..idx], Some(lines[idx..].join("\n"))),
        None => (lines.as_slice(), None),
    };
    let body = body_lines.join("\n");
    if let Some(neg_pos) = body.find("Negative prompt:") {
        let pos = body[..neg_pos].trim().to_owned();
        let neg = body[neg_pos + "Negative prompt:".len()..].trim().to_owned();
        if !pos.is_empty() && info.positive_prompt.is_none() {
            info.positive_prompt = Some(pos);
        }
        if !neg.is_empty() && info.negative_prompt.is_none() {
            info.negative_prompt = Some(neg);
        }
    } else if !body.trim().is_empty() && info.positive_prompt.is_none() {
        info.positive_prompt = Some(body.trim().to_owned());
    }
    info.raw_parameters = Some(raw.to_owned());

    if let Some(pline) = params_line {
        for seg in pline.split(',') {
            if let Some((k, v)) = seg.split_once(':') {
                let k = k.trim();
                let v = v.trim();
                if k.is_empty() || v.is_empty() {
                    continue;
                }
                match k.to_ascii_lowercase().as_str() {
                    "steps" => info.steps = Some(v.to_owned()),
                    "sampler" => info.sampler = Some(v.to_owned()),
                    "cfg scale" => info.cfg_scale = Some(v.to_owned()),
                    "seed" => info.seed = Some(v.to_owned()),
                    "size" => info.size = Some(v.to_owned()),
                    "model" => info.model = Some(v.to_owned()),
                    "model hash" if info.model.is_none() => info.model = Some(format!("hash:{v}")),
                    _ => info.extra_params.push((k.to_owned(), v.to_owned())),
                }
            }
        }
    }
}

fn empty_ai_generation_info() -> AiGenerationInfo {
    AiGenerationInfo {
        source: AiSource::Unknown,
        sources_detected: Vec::new(),
        positive_prompt: None,
        negative_prompt: None,
        model: None,
        sampler: None,
        steps: None,
        cfg_scale: None,
        seed: None,
        size: None,
        software: None,
        raw_parameters: None,
        comfy_workflow_json: None,
        comfy_prompt_json: None,
        novelai_description: None,
        novelai_comment: None,
        extra_params: Vec::new(),
    }
}

fn run_generic_hard_provenance(
    format: ImageSourceFormat,
    meta: &GenericContainerMetadata,
    decoded: &RgbaImageBuffer,
) -> HardProvenanceOutcome {
    let mut detected_tools = Vec::new();
    let mut evidence = Vec::new();
    let mut conclusive_count = 0usize;
    let mut has_informational_c2pa = false;
    let mut ai_info = empty_ai_generation_info();
    let fmt_label = format.label();

    // Collect text sources from EXIF tags, comments, IPTC, and XMP
    let mut text_sources: Vec<(String, String)> = Vec::new();
    for tag in &meta.exif_tags {
        if matches!(tag.tag_id, 0x010E | 0x0131 | 0x013B | 0x9286) {
            text_sources.push((format!("{fmt_label} EXIF {}", tag.name), tag.value.clone()));
        }
    }
    for (src, txt) in &meta.text_comments {
        text_sources.push((src.clone(), txt.clone()));
    }

    // 1. C2PA Content Credentials (JPEG APP11 JUMBF, WebP RIFF C2PA/JUMB, XMP)
    let mut has_jumbf = false;
    let mut has_xmp_c2pa = false;
    let mut c2pa_combined = String::new();
    let mut c2pa_containers: Vec<String> = Vec::new();

    for (label, bytes) in &meta.jumbf_c2pa_payloads {
        has_jumbf = true;
        if !c2pa_containers.iter().any(|c| c == label) {
            c2pa_containers.push(label.clone());
        }
        let text = extract_readable_utf8_runs(bytes);
        if !text.is_empty() {
            if !c2pa_combined.is_empty() {
                c2pa_combined.push(' ');
            }
            c2pa_combined.push_str(&text);
        }
    }

    for xmp in &meta.xmp_packets {
        let low = xmp.to_ascii_lowercase();
        let mentions_c2pa = low.contains("c2pa")
            || low.contains("jumb")
            || low.contains("trainedalgorithmicmedia")
            || low.contains("compositewithtrainedalgorithmicmedia")
            || low.contains("digitalsourcetype");
        if mentions_c2pa {
            has_xmp_c2pa = true;
            let xmp_label = format!("{fmt_label} XMP");
            if !c2pa_containers.iter().any(|c| c == &xmp_label) {
                c2pa_containers.push(xmp_label);
            }
            if !c2pa_combined.is_empty() {
                c2pa_combined.push(' ');
            }
            c2pa_combined.push_str(xmp);
        }
    }

    let mut c2pa_out = None;
    if has_jumbf || has_xmp_c2pa {
        let combined_lower = c2pa_combined.to_ascii_lowercase();
        let digital_source_type = detect_digital_source_type(&c2pa_combined);
        let claim_generator = detect_generator_name(&combined_lower);
        let container_desc = if c2pa_containers.is_empty() {
            format!("{fmt_label} 元数据")
        } else {
            c2pa_containers.join(" / ")
        };
        let raw_snippet = sanitize_snippet(&c2pa_combined, 200);
        let snippet = if raw_snippet.is_empty() {
            container_desc.clone()
        } else {
            raw_snippet
        };

        let is_ai_claim = digital_source_type
            .as_deref()
            .is_some_and(is_ai_digital_source_type)
            || claim_generator.is_some();

        let c2pa_info = C2paInfo {
            has_cabx_chunk: false,
            has_xmp_c2pa: has_xmp_c2pa || has_jumbf,
            digital_source_type: digital_source_type.clone(),
            claim_generator: claim_generator.clone(),
            chunk_index: None,
            snippet,
        };

        if is_ai_claim {
            conclusive_count += 1;
            let gen_label = c2pa_info
                .claim_generator
                .as_deref()
                .map(|g| format!("C2PA · {g}"))
                .unwrap_or_else(|| "C2PA · AI Content Credentials".to_string());
            push_unique_tool(&mut detected_tools, gen_label);

            let source_label = c2pa_info
                .digital_source_type
                .as_deref()
                .unwrap_or("AI Claim Generator");
            let gen_desc = c2pa_info
                .claim_generator
                .as_deref()
                .unwrap_or("未具名签发方");
            let gen_desc_en = c2pa_info
                .claim_generator
                .as_deref()
                .unwrap_or("Unspecified issuer");

            evidence.push(AiEvidenceItem {
                kind: AiEvidenceKind::C2paCredential,
                strength: AiEvidenceStrength::Conclusive,
                score_delta: 98.0,
                title_zh: "检测到 C2PA AI 生成内容凭据".to_string(),
                title_en: "C2PA AI Content Credentials detected".to_string(),
                detail_zh: format!(
                    "在 {container_desc} 中发现 C2PA 声明（来源类型：{source_label}，签发工具：{gen_desc}）。"
                ),
                detail_en: format!(
                    "Found C2PA manifest in {container_desc} (digitalSourceType: {source_label}, generator: {gen_desc_en})."
                ),
                explain_zh: "C2PA 是国际通用的内容溯源凭据标准，OpenAI、Adobe Firefly、Google 等平台会在生成图中嵌入 JUMBF 或 XMP 声明标明算法生成来源。".to_string(),
                explain_en: "C2PA Content Credentials is an industry provenance standard used by OpenAI, Adobe Firefly, Google, and others to declare algorithmic generation inside JUMBF or XMP segments.".to_string(),
                chunk_index: None,
            });
        } else {
            has_informational_c2pa = true;
            let is_digital_capture = c2pa_info
                .digital_source_type
                .as_deref()
                .is_some_and(|s| s.eq_ignore_ascii_case("digitalCapture"));
            let (strength, score_delta) = if is_digital_capture {
                (AiEvidenceStrength::CounterEvidence, -18.0)
            } else {
                (AiEvidenceStrength::Moderate, 0.0)
            };
            evidence.push(AiEvidenceItem {
                kind: AiEvidenceKind::C2paCredential,
                strength,
                score_delta,
                title_zh: "检测到 C2PA 内容凭据（未含明确 AI 声明）".to_string(),
                title_en: "C2PA Content Credentials found (no explicit AI claim)".to_string(),
                detail_zh: format!(
                    "在 {container_desc} 中发现 C2PA 结构，来源类型：{}，未出现 trainedAlgorithmicMedia 或已知 AI 签发方声明。",
                    c2pa_info
                        .digital_source_type
                        .as_deref()
                        .unwrap_or("未声明")
                ),
                detail_en: format!(
                    "C2PA structure present in {container_desc} (source type: {}), without trainedAlgorithmicMedia or a known AI generator claim.",
                    c2pa_info
                        .digital_source_type
                        .as_deref()
                        .unwrap_or("unspecified")
                ),
                explain_zh: "部分现代相机与修图软件也会写入 C2PA 溯源凭据，仅凭存在 C2PA 容器本身并不能判定为 AI 生成。".to_string(),
                explain_en: "Modern cameras and photo editors also embed C2PA provenance manifests, so the mere presence of a C2PA container does not by itself imply AI generation.".to_string(),
                chunk_index: None,
            });
        }
        c2pa_out = Some(c2pa_info);
    }

    // 2. Chinese National Standard AIGC JSON across comments, IPTC, XMP, and EXIF
    let mut national_aigc: Option<NationalAigcInfo> = None;
    let mut national_aigc_source: Option<String> = None;
    for (src, txt) in &text_sources {
        if let Some(aigc) = extract_national_aigc_from_text(txt) {
            national_aigc = Some(aigc);
            national_aigc_source = Some(src.clone());
            break;
        }
    }
    if national_aigc.is_none() {
        for xmp in &meta.xmp_packets {
            if let Some(aigc) = extract_national_aigc_from_text(xmp) {
                national_aigc = Some(aigc);
                national_aigc_source = Some(format!("{fmt_label} XMP"));
                break;
            }
        }
    }
    if let Some(ref aigc) = national_aigc {
        conclusive_count += 1;
        let tool_label = friendly_aigc_producer_label(aigc.content_producer.as_deref());
        push_unique_tool(&mut detected_tools, tool_label);

        let producer_disp = aigc
            .content_producer
            .as_deref()
            .map(|s| sanitize_snippet(s, 48))
            .unwrap_or_else(|| "未填写".to_string());
        let label_disp = aigc.label.as_deref().unwrap_or("-");
        let id_disp = aigc
            .produce_id
            .as_deref()
            .map(|s| sanitize_snippet(s, 40))
            .unwrap_or_else(|| "-".to_string());
        let src_disp = national_aigc_source.as_deref().unwrap_or(fmt_label);

        evidence.push(AiEvidenceItem {
            kind: AiEvidenceKind::NationalAigc,
            strength: AiEvidenceStrength::Conclusive,
            score_delta: 98.0,
            title_zh: "检测到国标 AIGC 隐式生成标识".to_string(),
            title_en: "National Standard AIGC metadata detected".to_string(),
            detail_zh: format!(
                "在 {src_disp} 中检出 AIGC 声明 Label={label_disp}，生成服务商：{producer_disp}，内容编号：{id_disp}。"
            ),
            detail_en: format!(
                "Found AIGC declaration in {src_disp}: Label={label_disp}, ContentProducer={producer_disp}, ProduceID={id_disp}."
            ),
            explain_zh: "依据《人工智能生成合成内容标识办法》，合规平台会在图像元数据段中写入标准 AIGC JSON 以声明内容由人工智能生成。".to_string(),
            explain_en: "Under China's AIGC labeling standard, compliant platforms embed an AIGC JSON record declaring Label, ContentProducer, and ProduceID.".to_string(),
            chunk_index: None,
        });
    }

    // 3. Hard AI Generator Signatures in EXIF UserComment / ImageDescription / Software / COM / IPTC / XMP
    let mut seen_hard_tools: HashSet<String> = HashSet::new();
    let mut push_hard_tool = |tool: &str, detail_zh: String, detail_en: String| {
        if seen_hard_tools.insert(tool.to_string()) {
            push_unique_tool(&mut detected_tools, tool);
            conclusive_count += 1;
            evidence.push(AiEvidenceItem {
                kind: AiEvidenceKind::HardMetadata,
                strength: AiEvidenceStrength::Conclusive,
                score_delta: 96.0,
                title_zh: format!("检测到 {tool} 生成元数据"),
                title_en: format!("{tool} generation metadata detected"),
                detail_zh,
                detail_en,
                explain_zh: "AI 绘图软件在导出图像时会将提示词、随机种子、模型或生成标识写入 EXIF、注释段或 XMP 中，属于直接可核验的硬证据。".to_string(),
                explain_en: "AI image tools embed prompts, seeds, model names, or generator signatures into EXIF, comment segments, or XMP on export, providing directly verifiable provenance.".to_string(),
                chunk_index: None,
            });
        }
    };

    for (src, txt) in &text_sources {
        let trimmed = txt.trim();
        let low = trimmed.to_ascii_lowercase();
        if trimmed.is_empty() {
            continue;
        }

        // A1111 / SD WebUI / Forge parameters
        if (low.contains("steps:") && (low.contains("sampler:") || low.contains("seed:") || low.contains("cfg scale:")))
            || (low.contains("negative prompt:") && low.contains("steps:"))
        {
            if !ai_info.sources_detected.contains(&AiSource::StableDiffusionA1111) {
                ai_info.sources_detected.push(AiSource::StableDiffusionA1111);
            }
            if ai_info.source == AiSource::Unknown {
                ai_info.source = AiSource::StableDiffusionA1111;
            }
            parse_a1111_kv_into_info(trimmed, &mut ai_info);
            let tool_name = if low.contains("forge") || low.contains("reforge") {
                "SD WebUI Forge"
            } else {
                "Stable Diffusion WebUI (A1111)"
            };
            push_hard_tool(
                tool_name,
                format!("在 {src} 中检测到 {tool_name} 生成参数。"),
                format!("Found {tool_name} generation parameters in {src}."),
            );
        }

        // ComfyUI JSON workflow / prompt graph
        if (low.contains("\"class_type\"") && (low.contains("\"inputs\"") || low.contains("ksampler") || low.contains("cliptextencode")))
            || (low.contains("\"nodes\"") && low.contains("\"links\"") && low.contains("\"last_node_id\""))
            || low.contains("comfyui")
        {
            if !ai_info.sources_detected.contains(&AiSource::ComfyUi) {
                ai_info.sources_detected.push(AiSource::ComfyUi);
            }
            if ai_info.source == AiSource::Unknown {
                ai_info.source = AiSource::ComfyUi;
            }
            if trimmed.starts_with('{') {
                if low.contains("\"class_type\"") && ai_info.comfy_prompt_json.is_none() {
                    ai_info.comfy_prompt_json = Some(trimmed.to_owned());
                } else if ai_info.comfy_workflow_json.is_none() {
                    ai_info.comfy_workflow_json = Some(trimmed.to_owned());
                }
            }
            push_hard_tool(
                "ComfyUI",
                format!("在 {src} 中检测到 ComfyUI 节点工作流或标识。"),
                format!("Found ComfyUI node workflow or signature in {src}."),
            );
        }

        // NovelAI
        if low.contains("novelai")
            || (trimmed.starts_with('{') && low.contains("\"uc\"") && low.contains("\"sampler\""))
        {
            if !ai_info.sources_detected.contains(&AiSource::NovelAi) {
                ai_info.sources_detected.push(AiSource::NovelAi);
            }
            if ai_info.source == AiSource::Unknown {
                ai_info.source = AiSource::NovelAi;
            }
            if ai_info.novelai_comment.is_none() {
                ai_info.novelai_comment = Some(trimmed.to_owned());
            }
            push_hard_tool(
                "NovelAI",
                format!("在 {src} 中检测到 NovelAI 生成元数据。"),
                format!("Found NovelAI generation metadata in {src}."),
            );
        }

        // Midjourney
        if low.contains("midjourney")
            || (low.contains("--v ") && low.contains("--ar "))
            || low.contains("job id:")
        {
            push_hard_tool(
                "Midjourney",
                format!("在 {src} 中检测到 Midjourney 生成参数或标识。"),
                format!("Found Midjourney prompt flags or signature in {src}."),
            );
        }

        // Other known tools & generators in EXIF Software / comments
        if low.contains("invokeai") || low.contains("sd-metadata") {
            push_hard_tool(
                "InvokeAI",
                format!("在 {src} 中检测到 InvokeAI 生成参数。"),
                format!("Found InvokeAI generation metadata in {src}."),
            );
        }
        if low.contains("fooocus") {
            push_hard_tool(
                "Fooocus",
                format!("在 {src} 中检测到 Fooocus 生成方案。"),
                format!("Found Fooocus generation scheme in {src}."),
            );
        }
        if low.contains("swarmui") || low.contains("sui_image_params") {
            push_hard_tool(
                "SwarmUI",
                format!("在 {src} 中检测到 SwarmUI 生成参数。"),
                format!("Found SwarmUI generation parameters in {src}."),
            );
        }
        if low.contains("draw things") {
            push_hard_tool(
                "Draw Things",
                format!("在 {src} 中检测到 Draw Things 生成标识。"),
                format!("Found Draw Things generator signature in {src}."),
            );
        }
        if low.contains("stable diffusion")
            && !ai_info
                .sources_detected
                .contains(&AiSource::StableDiffusionA1111)
        {
            push_hard_tool(
                "Stable Diffusion",
                format!("在 {src} 中检测到 Stable Diffusion 生成标识。"),
                format!("Found Stable Diffusion generator signature in {src}."),
            );
        }
        if let Some(gen_name) = detect_generator_name(&low) {
            if national_aigc.is_none() && c2pa_out.is_none() {
                push_hard_tool(
                    &gen_name,
                    format!("在 {src} 中检测到 {gen_name} 生成标识。"),
                    format!("Found {gen_name} generator signature in {src}."),
                );
            }
        }
    }

    // XMP generator mentions when not already captured via C2PA or National AIGC
    if c2pa_out.is_none() && national_aigc.is_none() {
        for xmp in &meta.xmp_packets {
            let low = xmp.to_ascii_lowercase();
            if let Some(gen_name) = detect_generator_name(&low) {
                push_hard_tool(
                    &gen_name,
                    format!("在 {fmt_label} XMP 元数据中检测到 {gen_name} 生成声明。"),
                    format!("Found {gen_name} declaration inside {fmt_label} XMP metadata."),
                );
            } else if low.contains("stable diffusion") {
                push_hard_tool(
                    "Stable Diffusion",
                    format!("在 {fmt_label} XMP 元数据中检测到 Stable Diffusion 生成标识。"),
                    format!("Found Stable Diffusion signature inside {fmt_label} XMP metadata."),
                );
            } else if low.contains("comfyui") {
                push_hard_tool(
                    "ComfyUI",
                    format!("在 {fmt_label} XMP 元数据中检测到 ComfyUI 生成标识。"),
                    format!("Found ComfyUI signature inside {fmt_label} XMP metadata."),
                );
            }
        }
    }

    // 4. Stealth PNGInfo / RGB invisible LSB watermark (works on lossless WebP / BMP / RGBA)
    let stealth_watermark = detect_stealth_watermark(decoded);
    if let Some(ref stealth) = stealth_watermark {
        conclusive_count += 1;
        let is_novelai = stealth.decoded_text.contains("\"uc\"")
            || stealth.decoded_text.to_ascii_lowercase().contains("novelai")
            || stealth.decoded_text.contains("\"sampler\"");
        let tool_label = if is_novelai {
            "NovelAI (Stealth 隐形水印)".to_string()
        } else {
            format!("Stealth PNGInfo ({})", stealth.mode)
        };
        push_unique_tool(&mut detected_tools, tool_label);

        let channel_zh = if stealth.alpha_channel {
            "Alpha 透明通道最低位 (LSB)"
        } else {
            "RGB 交错通道最低位 (LSB)"
        };
        let channel_en = if stealth.alpha_channel {
            "Alpha channel LSB"
        } else {
            "RGB interleaved LSB"
        };
        let comp_zh = if stealth.compressed {
            "GZIP 压缩"
        } else {
            "明文 UTF-8"
        };
        let comp_en = if stealth.compressed {
            "GZIP-compressed"
        } else {
            "uncompressed UTF-8"
        };
        let preview = sanitize_snippet(&stealth.decoded_text, 120);

        evidence.push(AiEvidenceItem {
            kind: AiEvidenceKind::StealthWatermark,
            strength: AiEvidenceStrength::Conclusive,
            score_delta: 99.0,
            title_zh: format!("解码出像素级隐形水印 ({})", stealth.mode),
            title_en: format!("Decoded pixel-level stealth watermark ({})", stealth.mode),
            detail_zh: format!(
                "从逐列 {channel_zh} 中提取出 {} 字节（{comp_zh}）隐藏生成信息，预览：{}",
                stealth.payload_bytes, preview
            ),
            detail_en: format!(
                "Extracted {} bytes ({comp_en}) of hidden generation info from column-major {channel_en}. Preview: {}",
                stealth.payload_bytes, preview
            ),
            explain_zh: "即使图片外部的文本块已被彻底删除，NovelAI 与部分 WebUI 插件仍会把生成参数隐藏在像素最低有效位中，肉眼不可见但可被完整还原。".to_string(),
            explain_en: "Even after metadata segments are stripped, NovelAI and WebUI stealth plugins hide generation parameters inside pixel least-significant bits invisible to the human eye.".to_string(),
            chunk_index: None,
        });
    }

    let ai_metadata = (!ai_info.sources_detected.is_empty()).then_some(ai_info);

    HardProvenanceOutcome {
        has_hard_evidence: conclusive_count > 0,
        conclusive_count,
        detected_tools,
        evidence,
        ai_metadata,
        c2pa: c2pa_out,
        national_aigc,
        stealth_watermark,
        has_informational_c2pa,
    }
}

fn analyze_generic_codec_and_exif(
    format: ImageSourceFormat,
    meta: &GenericContainerMetadata,
    decoded: &RgbaImageBuffer,
    is_graphic: bool,
) -> CodecExifResult {
    let mut evidence = Vec::new();
    let mut exif_counter_delta = 0.0f32;
    let mut has_real_camera_exif = false;
    let fmt_label = format.label();

    if !meta.exif_tags.is_empty() {
        let container_zh = format!("{fmt_label} EXIF 元数据");
        let container_en = format!("{fmt_label} EXIF metadata");
        if let Some((delta, item)) =
            evaluate_camera_exif_tags(&meta.exif_tags, &container_zh, &container_en, None)
        {
            has_real_camera_exif = true;
            exif_counter_delta = delta;
            evidence.push(item);
        }
    }

    let mut codec_score = 0.0f32;
    let ai_dim = is_ai_native_dimension(decoded.width, decoded.height);
    let bare_container = meta.exif_tags.is_empty() && !meta.has_icc_profile;
    if ai_dim && !has_real_camera_exif && !is_graphic {
        codec_score = if bare_container { 44.0 } else { 28.0 };
        let strength = if bare_container {
            AiEvidenceStrength::Moderate
        } else {
            AiEvidenceStrength::Weak
        };
        evidence.push(AiEvidenceItem {
            kind: AiEvidenceKind::ResolutionCodec,
            strength,
            score_delta: if bare_container { 9.0 } else { 5.0 },
            title_zh: format!("分辨率 {}x{} 命中常见 AI 原生尺寸", decoded.width, decoded.height),
            title_en: format!(
                "Dimensions {}x{} match common AI native size",
                decoded.width, decoded.height
            ),
            detail_zh: if bare_container {
                format!(
                    "{fmt_label} 图像尺寸为 {}x{} 且未携带相机 EXIF 或 ICC 配置文件，符合常见扩散模型导出结构。",
                    decoded.width, decoded.height
                )
            } else {
                format!(
                    "{fmt_label} 图像尺寸为 {}x{}，与常见扩散模型原生分辨率一致，仅作辅助参考。",
                    decoded.width, decoded.height
                )
            },
            detail_en: if bare_container {
                format!(
                    "{fmt_label} resolution is {}x{} with no camera EXIF or ICC profile, matching typical diffusion-pipeline exports.",
                    decoded.width, decoded.height
                )
            } else {
                format!(
                    "{fmt_label} resolution {}x{} matches a common AI diffusion size; treated as a mild supporting hint only.",
                    decoded.width, decoded.height
                )
            },
            explain_zh: "扩散模型常以 64 像素倍数的固定分辨率出图，但人工裁剪或设计图也可能使用相同尺寸，因此仅作弱辅助线索。".to_string(),
            explain_en: "Diffusion models often generate at fixed multiples of 64 pixels, though cropped photos or designs can share those dimensions, so this is only a mild clue.".to_string(),
            chunk_index: None,
        });
    }

    CodecExifResult {
        codec_fingerprint_score: codec_score,
        exif_counter_delta,
        evidence,
    }
}

// ---------------------------------------------------------------------------
// Main Detection Entrypoints & Neural Score Fusion
// ---------------------------------------------------------------------------

fn assemble_detection_report(
    source_format: ImageSourceFormat,
    mut hard: HardProvenanceOutcome,
    spatial: SpatialForensicsResult,
    spectral: SpectralFftResult,
    codec_exif: CodecExifResult,
) -> AiDetectionReport {
    let mut evidence = Vec::new();
    evidence.append(&mut hard.evidence);

    // Append statistical evidence items when notable
    if !spectral.fft_peak_coords.is_empty() {
        let strength = if spectral.fft_peak_coords.len() >= 3 || spectral.max_peak_z >= 8.5 {
            AiEvidenceStrength::Strong
        } else {
            AiEvidenceStrength::Moderate
        };
        evidence.push(AiEvidenceItem {
            kind: AiEvidenceKind::SpectralFft,
            strength,
            score_delta: (spectral.score * 0.42).round(),
            title_zh: format!("2D 频谱发现 {} 处周期性异常尖峰", spectral.fft_peak_coords.len()),
            title_en: format!("2D FFT found {} periodic off-axis spike(s)", spectral.fft_peak_coords.len()),
            detail_zh: format!(
                "在 {}x{} 汉宁窗频谱中检测到偏离主轴的周期性峰值（最高偏离 {:.1}σ，中高频衰减比 {:.2}）。",
                spectral.fft_size, spectral.fft_size, spectral.max_peak_z, spectral.high_freq_dropoff_ratio
            ),
            detail_en: format!(
                "Detected off-axis periodic spikes in {}x{} Hann-windowed FFT (peak {:.1}σ above ring median, mid/high ratio {:.2}).",
                spectral.fft_size, spectral.fft_size, spectral.max_peak_z, spectral.high_freq_dropoff_ratio
            ),
            explain_zh: "反卷积上采样器或神经解码器常会在频域留下规则棋盘状周期尖峰，可切换到 2D 频谱图查看琥珀色圆环标记位置。".to_string(),
            explain_en: "Neural upsamplers and transposed convolutions often leave regular checkerboard spikes in frequency space, highlighted by amber rings in the 2D FFT Spectrum view.".to_string(),
            chunk_index: None,
        });
    } else if spectral.score >= 15.0 {
        evidence.push(AiEvidenceItem {
            kind: AiEvidenceKind::SpectralFft,
            strength: AiEvidenceStrength::Weak,
            score_delta: (spectral.score * 0.25).round(),
            title_zh: "频谱高频能量衰减偏快".to_string(),
            title_en: "Elevated high-frequency spectral roll-off".to_string(),
            detail_zh: format!(
                "中频与高频径向能量比值为 {:.2}，高频微纹理相对偏弱。",
                spectral.high_freq_dropoff_ratio
            ),
            detail_en: format!(
                "Radial mid-to-high frequency energy ratio is {:.2}, indicating softer fine detail.",
                spectral.high_freq_dropoff_ratio
            ),
            explain_zh: "部分扩散模型与强降噪滤镜都会衰减图像最高频纹理，此项仅作为辅助统计信号。".to_string(),
            explain_en: "Both diffusion decoders and heavy denoising attenuate the highest spatial frequencies, so this serves as a supporting signal only.".to_string(),
            chunk_index: None,
        });
    }

    if spatial.noise_residual_score >= 28.0 {
        let strength = if spatial.noise_residual_score >= 60.0 {
            AiEvidenceStrength::Strong
        } else {
            AiEvidenceStrength::Moderate
        };
        evidence.push(AiEvidenceItem {
            kind: AiEvidenceKind::NoiseResidual,
            strength,
            score_delta: (spatial.noise_residual_score * 0.25).round(),
            title_zh: "高频噪声残差分布异常".to_string(),
            title_en: "Unusual high-pass noise residual profile".to_string(),
            detail_zh: format!(
                "平均残差 {:.2}，RGB 残差跨通道相关性 {:.2}，极平滑像素占比 {:.0}%。",
                spatial.mean_residual,
                spatial.mean_rgb_corr,
                spatial.ultra_smooth_ratio * 100.0
            ),
            detail_en: format!(
                "Mean residual {:.2}, RGB cross-channel correlation {:.2}, ultra-smooth pixel share {:.0}%.",
                spatial.mean_residual,
                spatial.mean_rgb_corr,
                spatial.ultra_smooth_ratio * 100.0
            ),
            explain_zh: "真实相机传感器噪点在三通道间通常较独立，而神经解码器重建的高频残差更容易呈现高相关性或局部蜡质感平滑。".to_string(),
            explain_en: "Camera sensor noise is usually less correlated across RGB channels, whereas neural VAE residuals often exhibit tight inter-channel correlation or waxy smoothness.".to_string(),
            chunk_index: None,
        });
    }

    if spatial.patch_consistency_score >= 28.0 {
        let strength = if spatial.patch_consistency_score >= 60.0 {
            AiEvidenceStrength::Strong
        } else {
            AiEvidenceStrength::Moderate
        };
        evidence.push(AiEvidenceItem {
            kind: AiEvidenceKind::PatchConsistency,
            strength,
            score_delta: (spatial.patch_consistency_score * 0.20).round(),
            title_zh: "局部区块噪声一致性偏低".to_string(),
            title_en: "Patch-level noise inconsistency detected".to_string(),
            detail_zh: format!(
                "在 {}x{} 网格分区中，各区块残差离散系数为 {:.2}，存在局部过度平滑与锐化并存。",
                spatial.patch_grid_w, spatial.patch_grid_h, spatial.patch_cv
            ),
            detail_en: format!(
                "Across the {}x{} patch grid, residual coefficient of variation is {:.2}, showing uneven micro-texture regions.",
                spatial.patch_grid_w, spatial.patch_grid_h, spatial.patch_cv
            ),
            explain_zh: "AI 生成图或局部重绘（Inpainting）常在相邻区域产生不一致的颗粒感，可切换至局部异常热力图定位具体位置。".to_string(),
            explain_en: "AI generation and inpainting can leave neighboring blocks with mismatched grain levels; switch to Patch Heatmap to inspect those zones.".to_string(),
            chunk_index: None,
        });
    }

    evidence.extend(codec_exif.evidence);

    // 5. Fusion scoring
    let provenance_score = if hard.has_hard_evidence {
        100.0
    } else if hard.has_informational_c2pa {
        30.0
    } else {
        0.0
    };

    let (verdict, confidence) = if hard.has_hard_evidence {
        let conf = (96.0 + (hard.conclusive_count.min(4) as f32)).clamp(96.0, 100.0);
        (AiVerdict::ConfirmedAi, conf)
    } else {
        let mut blended = 0.42 * spectral.score
            + 0.25 * spatial.noise_residual_score
            + 0.20 * spatial.patch_consistency_score
            + 0.13 * codec_exif.codec_fingerprint_score
            + codec_exif.exif_counter_delta;

        if spatial.is_graphic_or_low_color {
            blended = (blended * 0.28).min(34.0);
        }

        let conf = blended.clamp(2.0, 92.0);
        let verdict = if conf >= 68.0 {
            AiVerdict::LikelyAi
        } else if conf >= 40.0 {
            AiVerdict::Suspicious
        } else {
            AiVerdict::LikelyOrganic
        };
        (verdict, conf)
    };

    let scores = AiSignalScores {
        provenance_score,
        spectral_fft_score: spectral.score,
        noise_residual_score: spatial.noise_residual_score,
        patch_consistency_score: spatial.patch_consistency_score,
        codec_fingerprint_score: codec_exif.codec_fingerprint_score,
        is_graphic_or_low_color: spatial.is_graphic_or_low_color,
    };

    let (summary_zh, summary_en) = build_summary_strings(
        verdict,
        confidence,
        &hard.detected_tools,
        hard.has_hard_evidence,
        &scores,
        spectral.fft_peak_coords.len(),
    );

    let (caveat_zh, caveat_en) = build_caveat_strings(
        hard.has_hard_evidence,
        spatial.is_graphic_or_low_color,
    );

    AiDetectionReport {
        verdict,
        confidence,
        has_hard_evidence: hard.has_hard_evidence,
        detected_tools: hard.detected_tools,
        summary_zh,
        summary_en,
        caveat_zh,
        caveat_en,
        scores,
        evidence,
        ai_metadata: hard.ai_metadata,
        c2pa: hard.c2pa,
        national_aigc: hard.national_aigc,
        stealth_watermark: hard.stealth_watermark,
        patch_grid_w: spatial.patch_grid_w,
        patch_grid_h: spatial.patch_grid_h,
        patch_scores: spatial.patch_scores,
        fft_size: spectral.fft_size,
        fft_log_magnitude: spectral.fft_log_magnitude,
        fft_peak_coords: spectral.fft_peak_coords,
        neural_result: None,
        source_format,
    }
}

/// Runs the pure-Rust offline multi-signal AI detection and visual forensics engine.
///
/// If `decoded` is `None`, the document is decoded internally so Stealth PNGInfo,
/// 2D FFT spectral analysis, high-pass noise residual, and patch consistency all run.
pub fn detect_ai_image(
    doc: &PngDocument,
    decoded: Option<&RgbaImageBuffer>,
) -> AiDetectionReport {
    let entries = extract_text_entries(doc);
    let idx_map = chunk_index_map(doc);
    let ihdr = parse_ihdr(doc);

    let owned_decoded;
    let pixel_buf: Option<&RgbaImageBuffer> = match decoded {
        Some(buf) => Some(buf),
        None => {
            owned_decoded = decode_document(doc, &PreviewOptions::default())
                .ok()
                .map(|d| d.image);
            owned_decoded.as_ref()
        }
    };

    // 1. Hard provenance (metadata, C2PA, National AIGC, Stealth watermark)
    let hard = run_hard_provenance(doc, &entries, &idx_map, pixel_buf);

    // 2. Spatial noise residual & patch consistency + graphic/low-color guard
    let spatial = match pixel_buf {
        Some(buf) => analyze_noise_and_patches(ihdr.as_ref(), buf),
        None => SpatialForensicsResult {
            is_graphic_or_low_color: true,
            noise_residual_score: 0.0,
            patch_consistency_score: 0.0,
            patch_grid_w: 4,
            patch_grid_h: 4,
            patch_scores: vec![0.0; 16],
            mean_residual: 0.0,
            mean_rgb_corr: 0.0,
            patch_cv: 0.0,
            ultra_smooth_ratio: 0.0,
        },
    };

    // 3. Pure-Rust 2D FFT spectral analysis
    let spectral = match pixel_buf {
        Some(buf) => analyze_spectral_fft(buf, spatial.is_graphic_or_low_color),
        None => SpectralFftResult {
            fft_size: 64,
            fft_log_magnitude: vec![0.0; 64 * 64],
            fft_peak_coords: Vec::new(),
            score: 0.0,
            max_peak_z: 0.0,
            high_freq_dropoff_ratio: 1.0,
        },
    };

    // 4. Codec / Resolution / Camera EXIF
    let codec_exif = analyze_codec_and_exif(doc, ihdr.as_ref(), spatial.is_graphic_or_low_color);

    assemble_detection_report(ImageSourceFormat::Png, hard, spatial, spectral, codec_exif)
}

/// Runs native multi-format AI provenance, EXIF, Stealth watermark, and full pixel/spectral
/// forensics on JPEG, WebP, BMP, GIF, TIFF (or PNG) images without external dependencies.
pub fn detect_ai_generic_image(
    format: ImageSourceFormat,
    raw_bytes: &[u8],
    decoded: &RgbaImageBuffer,
) -> AiDetectionReport {
    if format == ImageSourceFormat::Png {
        if let Ok(doc) = PngDocument::from_bytes(raw_bytes) {
            return detect_ai_image(&doc, Some(decoded));
        }
    }

    let container_meta = match format {
        ImageSourceFormat::Jpeg => scan_jpeg_metadata(raw_bytes),
        ImageSourceFormat::Webp => scan_webp_metadata(raw_bytes),
        ImageSourceFormat::Gif => scan_gif_metadata(raw_bytes),
        ImageSourceFormat::Tiff => scan_tiff_metadata(raw_bytes),
        ImageSourceFormat::Png | ImageSourceFormat::Bmp | ImageSourceFormat::Other => {
            GenericContainerMetadata::default()
        }
    };

    let hard = run_generic_hard_provenance(format, &container_meta, decoded);
    let spatial = analyze_noise_and_patches(None, decoded);
    let spectral = analyze_spectral_fft(decoded, spatial.is_graphic_or_low_color);
    let codec_exif =
        analyze_generic_codec_and_exif(format, &container_meta, decoded, spatial.is_graphic_or_low_color);

    assemble_detection_report(format, hard, spatial, spectral, codec_exif)
}

fn compute_heuristic_baseline_score(report: &AiDetectionReport) -> f32 {
    let stat_signal = (0.42 * report.scores.spectral_fft_score
        + 0.25 * report.scores.noise_residual_score
        + 0.20 * report.scores.patch_consistency_score
        + 0.13 * report.scores.codec_fingerprint_score)
        .clamp(0.0, 100.0);

    let counter_delta: f32 = report
        .evidence
        .iter()
        .filter(|e| {
            matches!(
                e.kind,
                AiEvidenceKind::CameraExif | AiEvidenceKind::C2paCredential
            ) && e.strength == AiEvidenceStrength::CounterEvidence
        })
        .map(|e| e.score_delta)
        .sum();

    // Centered around 50.0 when neutral: statistical anomalies push upward toward 100,
    // real camera EXIF / digitalCapture C2PA counter-evidence pulls downward toward 0.
    (50.0 + stat_signal * 0.65 + counter_delta * 1.8).clamp(0.0, 100.0)
}

/// Fuses an offline neural ONNX detector prediction into an existing `AiDetectionReport`.
///
/// Idempotent across repeated calls (e.g. switching models): any prior `NeuralModel` evidence
/// entry is replaced cleanly, hard provenance (`ConfirmedAi`) is always preserved, and without
/// hard evidence the neural prediction carries 85% primary weight with `±15%` gentle EXIF/spectral
/// calibration.
pub fn fuse_neural_result(report: &mut AiDetectionReport, neural: NeuralModelResult) {
    let ai_prob = neural.ai_probability.clamp(0.0, 1.0);
    let real_prob = neural.real_probability.clamp(0.0, 1.0);
    let ai_pct = ai_prob * 100.0;
    let real_pct = real_prob * 100.0;
    let safe_model_name = sanitize_snippet(&neural.model_name, 80);

    // 1. Remove any prior neural evidence item so model switching stays idempotent
    report
        .evidence
        .retain(|item| item.kind != AiEvidenceKind::NeuralModel);

    // 2. Build and prepend crisp NeuralModel evidence item
    let strength = if ai_prob >= 0.75 || ai_prob <= 0.25 {
        AiEvidenceStrength::Strong
    } else {
        AiEvidenceStrength::Moderate
    };
    let score_delta = ((ai_prob - 0.5) * 170.0).round();
    let stance_zh = if ai_prob >= 0.75 {
        "高度倾向 AI 生成"
    } else if ai_prob >= 0.45 {
        "介于疑似与不确定区间"
    } else {
        "高度倾向实拍或常规图像"
    };
    let stance_en = if ai_prob >= 0.75 {
        "strongly leans AI-generated"
    } else if ai_prob >= 0.45 {
        "falls in an uncertain borderline band"
    } else {
        "strongly leans real/organic"
    };

    let neural_item = AiEvidenceItem {
        kind: AiEvidenceKind::NeuralModel,
        strength,
        score_delta,
        title_zh: format!("本地神经模型推断：AI 概率 {ai_pct:.1}%"),
        title_en: format!("Local neural model inference: {ai_pct:.1}% AI probability"),
        detail_zh: format!(
            "模型 {safe_model_name} 给出 AI 概率 {ai_pct:.1}% · 实拍概率 {real_pct:.1}%（{} 裁剪 TTA · 耗时 {}ms），判断{stance_zh}。",
            neural.tta_crops, neural.inference_ms
        ),
        detail_en: format!(
            "Model {safe_model_name} predicted AI {ai_pct:.1}% · Real {real_pct:.1}% ({} TTA crop(s) · {}ms), which {stance_en}.",
            neural.tta_crops, neural.inference_ms
        ),
        explain_zh: "离线 ONNX 视觉神经网络直接从图像语义纹理、光影结构与微特征评估生成概率，在无硬溯源元数据时作为核心判定信号（85% 主权重），并结合 EXIF 与频谱特征做轻量校准。".to_string(),
        explain_en: "The offline ONNX vision network evaluates image semantics, lighting structure, and micro-textures directly. Without hard provenance it acts as the primary signal (85% weight) with gentle EXIF and spectral calibration.".to_string(),
        chunk_index: None,
    };
    report.evidence.insert(0, neural_item);

    // 3. Apply score fusion policy
    if report.has_hard_evidence {
        report.verdict = AiVerdict::ConfirmedAi;
        report.confidence = report.confidence.clamp(96.0, 100.0);

        let tools_str = if report.detected_tools.is_empty() {
            "AI 生成工具".to_string()
        } else {
            report.detected_tools.join(" / ")
        };
        let tools_str_en = if report.detected_tools.is_empty() {
            "an AI generator".to_string()
        } else {
            report.detected_tools.join(" / ")
        };
        report.summary_zh = format!(
            "命中直接溯源硬证据（{tools_str}），综合置信度 {:.0}%，可确认为 AI 生成图像；本地神经模型 {safe_model_name} 复核 AI 概率 {ai_pct:.1}%。",
            report.confidence
        );
        report.summary_en = format!(
            "Verified hard provenance matched ({tools_str_en}) with {:.0}% confidence, confirming AI generation; local neural model {safe_model_name} corroborated with {ai_pct:.1}% AI probability.",
            report.confidence
        );
        report.neural_result = Some(neural);
        return;
    }

    let heur_score = compute_heuristic_baseline_score(report);
    let mut calibration = ((heur_score - 50.0) * 0.30).clamp(-15.0, 15.0);
    if report.scores.is_graphic_or_low_color {
        calibration *= 0.25;
    }

    let fused = (ai_prob * 100.0 + calibration).clamp(0.0, 100.0);
    let verdict = if fused >= 75.0 {
        AiVerdict::LikelyAi
    } else if fused >= 45.0 {
        AiVerdict::Suspicious
    } else {
        AiVerdict::LikelyOrganic
    };

    report.confidence = fused;
    report.verdict = verdict;

    let (summary_zh, summary_en) = match verdict {
        AiVerdict::LikelyAi => (
            format!(
                "未发现明文溯源硬证据，但本地神经模型 {safe_model_name} 预测 AI 概率 {ai_pct:.1}%（实拍 {real_pct:.1}%），结合 EXIF 与频谱轻量校准后综合风险 {fused:.0}%。"
            ),
            format!(
                "No explicit hard provenance found, but local neural model {safe_model_name} predicted {ai_pct:.1}% AI ({real_pct:.1}% Real); fused score is {fused:.0}% after gentle EXIF/spectral calibration."
            ),
        ),
        AiVerdict::Suspicious => (
            format!(
                "未发现直接溯源硬证据，本地神经模型 {safe_model_name} 预测 AI 概率 {ai_pct:.1}%（实拍 {real_pct:.1}%），融合校准评分 {fused:.0}%，建议结合频谱图与热力图进一步复核。"
            ),
            format!(
                "No direct provenance found; local neural model {safe_model_name} predicted {ai_pct:.1}% AI ({real_pct:.1}% Real) with a fused score of {fused:.0}%. Review the FFT and patch overlays alongside this score."
            ),
        ),
        AiVerdict::LikelyOrganic => (
            format!(
                "未检出 AI 溯源硬证据，本地神经模型 {safe_model_name} 预测实拍概率 {real_pct:.1}%（AI 概率 {ai_pct:.1}%），融合校准评分 {fused:.0}%，整体偏向实拍或常规图像。"
            ),
            format!(
                "No AI provenance detected; local neural model {safe_model_name} predicted {real_pct:.1}% Real ({ai_pct:.1}% AI) with a fused score of {fused:.0}%, leaning organic/standard."
            ),
        ),
        AiVerdict::ConfirmedAi => (
            format!("命中直接溯源硬证据，置信度 {fused:.0}%。"),
            format!("Hard provenance evidence verified ({fused:.0}% confidence)."),
        ),
    };

    let (caveat_zh, caveat_en) = if report.scores.is_graphic_or_low_color {
        (
            format!(
                "说明：当前综合结论以离线神经模型 {safe_model_name} 推断为主，并已对平面图形/低色数图像的统计校准做了衰减；二次压缩、风格化插画或重绘裁剪仍可能带来一定误差。"
            ),
            format!(
                "Note: This verdict is primarily driven by offline neural model {safe_model_name} with dampened statistical calibration for graphic/low-color content. Heavy recompression, stylized artwork, or cropping can still introduce uncertainty."
            ),
        )
    } else {
        (
            format!(
                "说明：未发现直接溯源硬证据时，结论以离线神经模型 {safe_model_name}（85% 主权重）结合 EXIF 与频谱轻量校准（正负 15%）得出；强烈后期修图、截图重压或大幅缩放可能影响概率评估。"
            ),
            format!(
                "Note: Without hard provenance, this result combines offline neural model {safe_model_name} (85% primary weight) with gentle EXIF and spectral calibration (up to 15% adjustment). Heavy retouching, screenshots, or aggressive resizing can shift probabilities."
            ),
        )
    };

    report.summary_zh = summary_zh;
    report.summary_en = summary_en;
    report.caveat_zh = caveat_zh;
    report.caveat_en = caveat_en;
    report.neural_result = Some(neural);
}

#[inline]
fn clean_prob(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn clean_three_class(tc: ThreeClassProbs) -> ThreeClassProbs {
    ThreeClassProbs {
        artificial: clean_prob(tc.artificial),
        deepfake: clean_prob(tc.deepfake),
        real: clean_prob(tc.real),
    }
}

/// Computes `(local_vs_bg_delta, effective_prob)` for a single model's multi-view outputs
/// so localized face-swaps or inpainted tiles are never diluted by a large authentic background.
pub fn compute_model_effective_prob(
    global_ai_prob: f32,
    face_max_prob: Option<f32>,
    local_max_prob: f32,
    background_median_prob: f32,
) -> (f32, f32) {
    let g = clean_prob(global_ai_prob);
    let fm = face_max_prob.map(clean_prob);
    let lm = clean_prob(local_max_prob);
    let bg = clean_prob(background_median_prob);

    let peak_local = fm.unwrap_or(0.0).max(lm);
    let delta = (peak_local - bg).clamp(0.0, 1.0);

    let effective = if let Some(fp) = fm {
        if fp >= 0.62 && (fp - bg) >= 0.22 {
            // Preserve localized face-swap peak without diluting it with background or global score.
            (0.85 * fp + 0.15 * g).max(fp * 0.95).max(g)
        } else {
            g.max(0.65 * g + 0.35 * peak_local)
        }
    } else if lm >= 0.72 && bg <= 0.38 && (lm - bg) >= 0.30 {
        // Preserve non-face local AI inpaint hotspot without global background dilution.
        (0.82 * lm + 0.18 * g).max(lm * 0.92).max(g)
    } else {
        g.max(0.65 * g + 0.35 * peak_local)
    };

    (delta, effective.clamp(0.0, 1.0))
}

/// Builds a normalized `PerModelEnsembleEntry` with computed `local_vs_bg_delta`,
/// `effective_prob`, and localized verdict summaries.
#[allow(clippy::too_many_arguments)]
pub fn build_per_model_ensemble_entry(
    model_id: impl Into<String>,
    model_name: impl Into<String>,
    specialty: ModelSpecialty,
    global_ai_prob: f32,
    face_max_prob: Option<f32>,
    local_max_prob: f32,
    background_median_prob: f32,
    three_class: Option<ThreeClassProbs>,
    three_class_face: Option<ThreeClassProbs>,
    tta_views: usize,
    inference_ms: u64,
) -> PerModelEnsembleEntry {
    let safe_name = sanitize_snippet(&model_name.into(), 80);
    let g = clean_prob(global_ai_prob);
    let fm = face_max_prob.map(clean_prob);
    let lm = clean_prob(local_max_prob).max(fm.unwrap_or(0.0));
    let bg = clean_prob(background_median_prob);
    let tc = three_class.map(clean_three_class);
    let tc_face = three_class_face.map(clean_three_class);

    let (delta, mut effective) = compute_model_effective_prob(g, fm, lm, bg);
    if let Some(tcf) = tc_face {
        if tcf.deepfake >= 0.55 && bg <= 0.45 {
            effective = effective.max(tcf.synthetic_prob().max(tcf.deepfake));
        }
    }

    let (verdict_zh, verdict_en) = if let Some(fp) = fm {
        if fp >= 0.65 && bg <= 0.45 && (fp - bg) >= 0.22 {
            (
                format!(
                    "人脸裁剪高危 {:.0}%（背景 {:.0}%，疑似局部换脸）",
                    fp * 100.0,
                    bg * 100.0
                ),
                format!(
                    "High face-crop risk {:.0}% vs {:.0}% background (suspected face-swap)",
                    fp * 100.0,
                    bg * 100.0
                ),
            )
        } else if effective >= 0.72 {
            (
                format!("高置信倾向 AI 生成（综合 {:.0}%）", effective * 100.0),
                format!("High-confidence AI signal ({:.0}% effective)", effective * 100.0),
            )
        } else if effective >= 0.45 {
            (
                format!("中度疑似合成特征（综合 {:.0}%）", effective * 100.0),
                format!("Moderately suspicious synthetic cues ({:.0}%)", effective * 100.0),
            )
        } else {
            (
                format!("偏向真实拍摄（全图 {:.0}% · 人脸 {:.0}%）", g * 100.0, fp * 100.0),
                format!("Leans authentic (global {:.0}%, face {:.0}%)", g * 100.0, fp * 100.0),
            )
        }
    } else if lm >= 0.75 && bg <= 0.35 && delta >= 0.35 {
        (
            format!(
                "局部区块异常 {:.0}%（背景 {:.0}%，疑似局部重绘）",
                lm * 100.0,
                bg * 100.0
            ),
            format!(
                "Local tile anomaly {:.0}% vs {:.0}% background (suspected inpaint)",
                lm * 100.0,
                bg * 100.0
            ),
        )
    } else if effective >= 0.72 {
        (
            format!("高置信倾向 AI 生成（综合 {:.0}%）", effective * 100.0),
            format!("High-confidence AI signal ({:.0}% effective)", effective * 100.0),
        )
    } else if effective >= 0.45 {
        (
            format!("中度疑似合成特征（综合 {:.0}%）", effective * 100.0),
            format!("Moderately suspicious synthetic cues ({:.0}%)", effective * 100.0),
        )
    } else {
        (
            format!("偏向真实拍摄（综合 {:.0}%）", effective * 100.0),
            format!("Leans authentic ({:.0}%)", effective * 100.0),
        )
    };

    PerModelEnsembleEntry {
        model_id: model_id.into(),
        model_name: safe_name,
        specialty,
        specialty_zh: specialty.label_zh().to_string(),
        specialty_en: specialty.label_en().to_string(),
        global_ai_prob: g,
        face_max_prob: fm,
        local_max_prob: lm,
        background_median_prob: bg,
        local_vs_bg_delta: delta,
        effective_prob: effective,
        three_class: tc,
        three_class_face: tc_face,
        tta_views: tta_views.max(1),
        inference_ms,
        verdict_zh,
        verdict_en,
    }
}

/// Aggregates multi-view (global, face crop, local tile, background) outputs across one or more
/// offline neural models using specialist-weighted, disagreement-aware consensus logic.
///
/// Explicitly prevents outdated global detectors (such as legacy diffusion models reading 0% on
/// FLUX.2 or localized face-swaps) from diluting specialist face-crop or frontier 2026 detections.
pub fn summarize_neural_ensemble(
    model_entries: Vec<PerModelEnsembleEntry>,
    detected_faces: Vec<DetectedFaceRegion>,
    local_tiles: Vec<NeuralTileScore>,
    face_detector_used: bool,
) -> NeuralEnsembleReport {
    let entries: Vec<PerModelEnsembleEntry> = model_entries
        .into_iter()
        .map(|mut e| {
            e.model_name = sanitize_snippet(&e.model_name, 80);
            e.specialty_zh = sanitize_snippet(
                if e.specialty_zh.trim().is_empty() {
                    e.specialty.label_zh()
                } else {
                    &e.specialty_zh
                },
                64,
            );
            e.specialty_en = sanitize_snippet(
                if e.specialty_en.trim().is_empty() {
                    e.specialty.label_en()
                } else {
                    &e.specialty_en
                },
                64,
            );
            e.global_ai_prob = clean_prob(e.global_ai_prob);
            e.face_max_prob = e.face_max_prob.map(clean_prob);
            e.local_max_prob = clean_prob(e.local_max_prob).max(e.face_max_prob.unwrap_or(0.0));
            e.background_median_prob = clean_prob(e.background_median_prob);
            e.local_vs_bg_delta = clean_prob(e.local_vs_bg_delta);
            e.effective_prob = clean_prob(e.effective_prob);
            e.three_class = e.three_class.map(clean_three_class);
            e.three_class_face = e.three_class_face.map(clean_three_class);
            e.verdict_zh = sanitize_snippet(&e.verdict_zh, 160);
            e.verdict_en = sanitize_snippet(&e.verdict_en, 160);
            e
        })
        .collect();

    let faces: Vec<DetectedFaceRegion> = detected_faces
        .into_iter()
        .map(|mut f| {
            f.detect_score = clean_prob(f.detect_score);
            f.best_fake_prob = clean_prob(f.best_fake_prob);
            f.mean_fake_prob = clean_prob(f.mean_fake_prob);
            f.top_model_name = sanitize_snippet(&f.top_model_name, 80);
            f
        })
        .collect();

    let tiles: Vec<NeuralTileScore> = local_tiles
        .into_iter()
        .map(|mut t| {
            t.fake_prob = clean_prob(t.fake_prob);
            t.top_model_name = sanitize_snippet(&t.top_model_name, 80);
            t
        })
        .collect();

    let total_inference_ms = entries
        .iter()
        .fold(0u64, |acc, e| acc.saturating_add(e.inference_ms));

    if entries.is_empty() {
        let rec = EnsembleRecommendationKind::ConsistentAuthentic;
        return NeuralEnsembleReport {
            recommendation: rec,
            recommended_confidence: 0.0,
            effective_ai_probability: 0.0,
            global_consensus_prob: 0.0,
            face_consensus_prob: None,
            local_peak_prob: 0.0,
            background_consensus_prob: 0.0,
            local_vs_bg_delta: 0.0,
            face_detector_used,
            detected_faces: faces,
            local_tiles: tiles,
            model_entries: entries,
            max_model_spread: 0.0,
            total_inference_ms,
            title_zh: "尚未运行离线神经联合模型".to_string(),
            title_en: "No Offline Neural Ensemble Models Executed".to_string(),
            reason_zh: "当前未传入任何神经模型推理结果，请先加载并运行至少一个本地 ONNX 模型。".to_string(),
            reason_en: "No neural model results were supplied; load and run at least one local ONNX model.".to_string(),
            disagreement_note_zh: None,
            disagreement_note_en: None,
        };
    }

    // 1. Specialist-weighted global, background, and effective averages
    let mut sum_global_w = 0.0_f32;
    let mut sum_global = 0.0_f32;
    let mut sum_bg = 0.0_f32;
    let mut sum_eff_w = 0.0_f32;
    let mut sum_eff = 0.0_f32;

    for e in &entries {
        let gw = e.specialty.global_weight();
        sum_global_w += gw;
        sum_global += e.global_ai_prob * gw;
        sum_bg += e.background_median_prob * gw;

        let lw = e.specialty.local_weight();
        sum_eff_w += lw;
        sum_eff += e.effective_prob * lw;
    }

    let global_consensus_prob = if sum_global_w > 0.0 {
        (sum_global / sum_global_w).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let background_consensus_prob = if sum_global_w > 0.0 {
        (sum_bg / sum_global_w).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let weighted_effective_prob = if sum_eff_w > 0.0 {
        (sum_eff / sum_eff_w).clamp(0.0, 1.0)
    } else {
        global_consensus_prob
    };

    // 2. Specialist-weighted face consensus (never let legacy 0% erase face specialist detections)
    let mut face_all_w = 0.0_f32;
    let mut face_all_sum = 0.0_f32;
    let mut face_spec_w = 0.0_f32;
    let mut face_spec_sum = 0.0_f32;
    let mut face_specialist_max = 0.0_f32;
    let mut top_face_model: Option<&PerModelEnsembleEntry> = None;

    for e in &entries {
        if let Some(fp) = e.face_max_prob {
            let fw = e.specialty.face_weight();
            face_all_w += fw;
            face_all_sum += fp * fw;
            if e.specialty.is_face_specialist() || e.specialty == ModelSpecialty::CrossGeneratorForensics
            {
                face_spec_w += fw;
                face_spec_sum += fp * fw;
            }
            if e.specialty.is_face_specialist() && fp > face_specialist_max {
                face_specialist_max = fp;
                top_face_model = Some(e);
            }
        }
    }

    let has_non_legacy = entries
        .iter()
        .any(|e| e.specialty != ModelSpecialty::LegacyDiffusion);
    let active_for_local: Vec<&PerModelEnsembleEntry> = if has_non_legacy {
        entries
            .iter()
            .filter(|e| e.specialty != ModelSpecialty::LegacyDiffusion)
            .collect()
    } else {
        entries.iter().collect()
    };

    let face_box_peak = faces
        .iter()
        .map(|f| f.best_fake_prob)
        .fold(0.0_f32, f32::max);
    let entry_local_peak = active_for_local
        .iter()
        .map(|e| e.local_max_prob.max(e.face_max_prob.unwrap_or(0.0)))
        .fold(0.0_f32, f32::max);

    let face_consensus_prob = if face_all_w > 0.0 {
        let all_avg = (face_all_sum / face_all_w).clamp(0.0, 1.0);
        let blended = if face_spec_w > 0.0 && face_specialist_max >= 0.65 {
            let spec_avg = (face_spec_sum / face_spec_w).clamp(0.0, 1.0);
            all_avg.max(0.75 * spec_avg + 0.25 * all_avg)
        } else {
            all_avg
        };
        Some(blended.clamp(0.0, 1.0))
    } else if !faces.is_empty() {
        Some(face_box_peak)
    } else {
        None
    };

    let has_face_evidence = !faces.is_empty() || face_consensus_prob.is_some();
    let local_peak_prob = entry_local_peak.clamp(0.0, 1.0);

    // Compute local-vs-background contrast strictly from same-model deltas on non-legacy
    // entries (falling back to all entries only when all entries are LegacyDiffusion), so a
    // flat-100% LegacyDiffusion outlier (delta == 0%) can never manufacture phantom contrast.
    let local_vs_bg_delta = active_for_local
        .iter()
        .map(|e| e.local_vs_bg_delta)
        .fold(0.0_f32, f32::max)
        .clamp(0.0, 1.0);

    // 3. Model spread and top/bottom entries
    let mut hi_entry = &entries[0];
    let mut lo_entry = &entries[0];
    for e in &entries[1..] {
        if e.effective_prob > hi_entry.effective_prob {
            hi_entry = e;
        }
        if e.effective_prob < lo_entry.effective_prob {
            lo_entry = e;
        }
    }
    let max_model_spread = if entries.len() >= 2 {
        (hi_entry.effective_prob - lo_entry.effective_prob).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // 4. Specialist signals for the 5-scenario decision matrix
    let frontier_entry = entries
        .iter()
        .filter(|e| e.specialty == ModelSpecialty::FrontierModernAi)
        .max_by(|a, b| a.global_ai_prob.total_cmp(&b.global_ai_prob));

    let is_full_frontier_ai = frontier_entry.is_some_and(|e| {
        e.global_ai_prob >= 0.78
            && (background_consensus_prob >= 0.50 || e.background_median_prob >= 0.50)
    });

    let non_face_tile_peak = if tiles.iter().any(|t| !t.is_face_region) {
        tiles
            .iter()
            .filter(|t| !t.is_face_region)
            .map(|t| t.fake_prob)
            .fold(0.0_f32, f32::max)
    } else if !has_face_evidence && tiles.is_empty() {
        entries
            .iter()
            .filter(|e| {
                e.specialty != ModelSpecialty::LegacyDiffusion
                    && (e.local_max_prob - e.background_median_prob) >= 0.35
            })
            .map(|e| e.local_max_prob)
            .fold(0.0_f32, f32::max)
    } else {
        0.0
    };

    let three_class_face_entry = entries
        .iter()
        .filter_map(|e| e.three_class_face.map(|tc| (e, tc)))
        .max_by(|a, b| a.1.deepfake.total_cmp(&b.1.deepfake));
    let three_class_face_deepfake = three_class_face_entry
        .map(|(_, tc)| tc.deepfake)
        .unwrap_or(0.0);

    let high_global_model_count = entries.iter().filter(|e| e.global_ai_prob >= 0.72).count();

    let strong_specialist_entry = entries
        .iter()
        .filter(|e| e.specialty.is_high_recall_specialist())
        .max_by(|a, b| a.effective_prob.total_cmp(&b.effective_prob));
    let strong_specialist_max = strong_specialist_entry
        .map(|e| e.effective_prob)
        .unwrap_or(0.0);

    // Scenario 1 triggers (Local Face-Swap / Local AI Inpainting)
    let cond_face_contrast = has_face_evidence
        && (face_consensus_prob.is_some_and(|fc| fc >= 0.62) || face_specialist_max >= 0.68)
        && background_consensus_prob <= 0.45
        && local_vs_bg_delta >= 0.25
        && !is_full_frontier_ai;

    let cond_non_face_inpaint = non_face_tile_peak >= 0.75
        && background_consensus_prob <= 0.35
        && local_vs_bg_delta >= 0.35
        && !is_full_frontier_ai;

    let cond_3class_deepfake_face =
        three_class_face_deepfake >= 0.55 && background_consensus_prob <= 0.45 && !is_full_frontier_ai;

    // Scenario 2 trigger (Full-Image AI Generated)
    let cond_full_ai =
        global_consensus_prob >= 0.70 || is_full_frontier_ai || high_global_model_count >= 2;

    // Scenario 3 trigger (Model Disagreement Review)
    let cond_disagreement =
        entries.len() >= 2 && max_model_spread >= 0.45 && strong_specialist_max >= 0.65;

    // Baseline candidate for Scenario 4 vs Scenario 5
    let mut candidate_eff = weighted_effective_prob.max(global_consensus_prob);
    if strong_specialist_max >= 0.65 {
        candidate_eff = candidate_eff.max(0.65 * strong_specialist_max + 0.35 * candidate_eff);
    }

    let (
        recommendation,
        effective_ai_probability,
        recommended_confidence,
        reason_zh,
        reason_en,
    ) = if cond_face_contrast || cond_non_face_inpaint || cond_3class_deepfake_face {
        let rec = EnsembleRecommendationKind::LocalFaceSwapOrInpaint;
        let eff = if cond_face_contrast || cond_3class_deepfake_face {
            let fc = face_consensus_prob.unwrap_or(face_specialist_max);
            let tc_syn = three_class_face_entry
                .map(|(_, tc)| tc.synthetic_prob().max(tc.deepfake))
                .unwrap_or(0.0);
            let spec_peak = face_specialist_max.max(tc_syn).max(fc);
            let blended = (0.60 * spec_peak + 0.40 * fc).max(fc);
            blended.clamp(0.62, 0.995)
        } else {
            non_face_tile_peak.clamp(0.68, 0.995)
        };
        let conf = (eff * 100.0).clamp(62.0, 99.0);

        let lead_name = top_face_model
            .map(|e| e.model_name.as_str())
            .or_else(|| three_class_face_entry.map(|(e, _)| e.model_name.as_str()))
            .unwrap_or(&hi_entry.model_name);

        let bg_pct = background_consensus_prob * 100.0;
        let delta_pct = local_vs_bg_delta * 100.0;

        let legacy_note_zh = if lo_entry.specialty == ModelSpecialty::LegacyDiffusion
            && lo_entry.effective_prob <= 0.20
            && entries.len() >= 2
        {
            format!(
                "经典全图模型 {} 仅给出 {:.0}%，原因是传统全图视角容易被大片真实背景稀释或存在 FLUX.2 等新一代换脸盲区，联合引擎已优先采纳人脸/局部专精对比信号。",
                lo_entry.model_name,
                lo_entry.global_ai_prob * 100.0
            )
        } else {
            "全图平均分容易被周围真实背景拉低，联合引擎以局部与背景的显著反差作为核心判据。".to_string()
        };
        let legacy_note_en = if lo_entry.specialty == ModelSpecialty::LegacyDiffusion
            && lo_entry.effective_prob <= 0.20
            && entries.len() >= 2
        {
            format!(
                "Legacy whole-image detector {} read only {:.0}% because global pooling dilutes small edits against authentic backgrounds or misses modern FLUX.2 swaps; specialist local/face contrast is prioritized.",
                lo_entry.model_name,
                lo_entry.global_ai_prob * 100.0
            )
        } else {
            "Whole-image pooling often dilutes localized edits against a real background, so the ensemble prioritizes this sharp local-vs-background contrast.".to_string()
        };

        let (r_zh, r_en) = if cond_face_contrast || cond_3class_deepfake_face {
            let face_peak_pct = face_specialist_max
                .max(face_consensus_prob.unwrap_or(0.0))
                .max(three_class_face_deepfake)
                * 100.0;
            let tc_clause_zh = if let Some((e, tc)) = three_class_face_entry {
                if tc.deepfake >= 0.55 {
                    format!(
                        "三分类模型 {} 在人脸裁剪上判定 Deepfake 占比 {:.0}%（AI {:.0}% · 实拍 {:.0}%）。",
                        e.model_name,
                        tc.deepfake * 100.0,
                        tc.artificial * 100.0,
                        tc.real * 100.0
                    )
                } else {
                    String::new()
                }
            } else {
                String::new()
            };
            let tc_clause_en = if let Some((e, tc)) = three_class_face_entry {
                if tc.deepfake >= 0.55 {
                    format!(
                        " Three-class model {} scored {:.0}% Deepfake on the face crop ({:.0}% Artificial, {:.0}% Real).",
                        e.model_name,
                        tc.deepfake * 100.0,
                        tc.artificial * 100.0,
                        tc.real * 100.0
                    )
                } else {
                    String::new()
                }
            } else {
                String::new()
            };
            (
                format!(
                    "在检测到的人脸区域中，专精模型 {} 给出高达 {:.0}% 的伪造倾向，而周围非人脸背景中位值仅 {:.0}%（局部与背景反差达 {:.0}%），呈典型局部换脸或人脸 AI 重绘特征。{}{}",
                    lead_name, face_peak_pct, bg_pct, delta_pct, tc_clause_zh, legacy_note_zh
                ),
                format!(
                    "On the detected face region, specialist {} flagged {:.0}% synthetic/fake probability while surrounding background tiles averaged only {:.0}% (contrast delta {:.0}%), matching a local face-swap or facial AI inpaint.{tc_clause_en} {legacy_note_en}",
                    lead_name, face_peak_pct, bg_pct, delta_pct
                ),
            )
        } else {
            let tile_pct = non_face_tile_peak * 100.0;
            (
                format!(
                    "非人脸局部扫描区块检出高达 {:.0}% 的 AI 生成峰值，而周围背景中位值仅 {:.0}%（局部与背景反差达 {:.0}%），高度疑似局部 AI 重绘或涂抹替换。{}",
                    tile_pct, bg_pct, delta_pct, legacy_note_zh
                ),
                format!(
                    "A non-face local scan tile peaked at {:.0}% AI probability while surrounding background tiles remained at {:.0}% (delta {:.0}%), strongly indicating local AI inpainting or regional synthesis. {legacy_note_en}",
                    tile_pct, bg_pct, delta_pct
                ),
            )
        };
        (rec, eff, conf, r_zh, r_en)
    } else if cond_full_ai {
        let rec = EnsembleRecommendationKind::FullImageAiGenerated;
        let eff = if is_full_frontier_ai {
            let f_prob = frontier_entry
                .map(|e| e.global_ai_prob)
                .unwrap_or(global_consensus_prob);
            (0.80 * f_prob + 0.20 * global_consensus_prob)
                .max(global_consensus_prob)
                .clamp(0.75, 0.995)
        } else if high_global_model_count >= 2 {
            let mut hi_w = 0.0_f32;
            let mut hi_sum = 0.0_f32;
            for e in &entries {
                if e.global_ai_prob >= 0.72 {
                    let w = e.specialty.global_weight();
                    hi_w += w;
                    hi_sum += e.global_ai_prob * w;
                }
            }
            let hi_avg = if hi_w > 0.0 {
                hi_sum / hi_w
            } else {
                global_consensus_prob
            };
            global_consensus_prob
                .max(0.90 * hi_avg + 0.10 * global_consensus_prob)
                .clamp(0.72, 0.995)
        } else {
            global_consensus_prob.clamp(0.70, 0.995)
        };
        let conf = (eff * 100.0).clamp(70.0, 99.0);

        let (r_zh, r_en) = if is_full_frontier_ai {
            let fe = frontier_entry.unwrap();
            if lo_entry.specialty == ModelSpecialty::LegacyDiffusion
                && lo_entry.global_ai_prob <= 0.25
                && entries.len() >= 2
            {
                (
                    format!(
                        "2026 前沿取证模型 {} 在全图（{:.0}%）与背景区域（{:.0}%）均检出强生成特征，符合新一代 FLUX.2 / 前沿扩散模型全图生成表现；旧代模型 {} 仅给出 {:.0}% 属跨代架构盲区，已按专精权重消除稀释。",
                        fe.model_name,
                        fe.global_ai_prob * 100.0,
                        fe.background_median_prob * 100.0,
                        lo_entry.model_name,
                        lo_entry.global_ai_prob * 100.0
                    ),
                    format!(
                        "Frontier 2026 detector {} strongly flagged both the full image ({:.0}%) and background ({:.0}%), consistent with full-image FLUX.2 or frontier-model generation; legacy model {} reading {:.0}% reflects a known generational blind spot.",
                        fe.model_name,
                        fe.global_ai_prob * 100.0,
                        fe.background_median_prob * 100.0,
                        lo_entry.model_name,
                        lo_entry.global_ai_prob * 100.0
                    ),
                )
            } else {
                (
                    format!(
                        "全图加权共识达 {:.0}%，前沿模型 {} 全图判定 {:.0}% 且背景区域同步呈现 {:.0}% 生成特征，指向整图 AI 生成。",
                        global_consensus_prob * 100.0,
                        fe.model_name,
                        fe.global_ai_prob * 100.0,
                        fe.background_median_prob * 100.0
                    ),
                    format!(
                        "Weighted global consensus reached {:.0}%, led by frontier detector {} at {:.0}% global and {:.0}% background, pointing to full-image AI generation.",
                        global_consensus_prob * 100.0,
                        fe.model_name,
                        fe.global_ai_prob * 100.0,
                        fe.background_median_prob * 100.0
                    ),
                )
            }
        } else {
            (
                format!(
                    "共 {} 个模型参与联合评估，全图加权共识 {:.0}%（其中 {} 个模型全图概率超过 72%，背景共识 {:.0}%），整体一致指向全图 AI 生成。",
                    entries.len(),
                    global_consensus_prob * 100.0,
                    high_global_model_count,
                    background_consensus_prob * 100.0
                ),
                format!(
                    "Across {} ensemble model(s), weighted global consensus reached {:.0}% ({} model(s) >= 72% global, background consensus {:.0}%), consistently indicating full-image AI generation.",
                    entries.len(),
                    global_consensus_prob * 100.0,
                    high_global_model_count,
                    background_consensus_prob * 100.0
                ),
            )
        };
        (rec, eff, conf, r_zh, r_en)
    } else if cond_disagreement {
        let rec = EnsembleRecommendationKind::ModelDisagreementReview;
        let spec_e = strong_specialist_entry.unwrap_or(hi_entry);
        let eff = (0.72 * spec_e.effective_prob
            + 0.28 * global_consensus_prob.max(weighted_effective_prob))
            .clamp(0.55, spec_e.effective_prob.max(0.55));
        let conf = (eff * 100.0).clamp(55.0, 85.0);

        let r_zh = format!(
            "各模型结论跨度达 {:.0}%：专精模型 {} 给出 {:.0}% 高风险预警，而 {} 仅给出 {:.0}%。为避免简单算术平均将新一代生成或未检出人脸的局部合成误判为真实照片，已保留高召回专精风险（{:.0}%），建议切换画布热力图并结合 8 维元数据证据复核。",
            max_model_spread * 100.0,
            spec_e.model_name,
            spec_e.effective_prob * 100.0,
            lo_entry.model_name,
            lo_entry.effective_prob * 100.0,
            eff * 100.0
        );
        let r_en = format!(
            "Ensemble models diverge by {:.0}%: specialist {} flagged {:.0}% risk while {} read only {:.0}%. Rather than naively averaging into a false 'real' verdict, the consensus retains an elevated {:.0}% suspicious risk; inspect canvas overlays and 8-pillar provenance evidence.",
            max_model_spread * 100.0,
            spec_e.model_name,
            spec_e.effective_prob * 100.0,
            lo_entry.model_name,
            lo_entry.effective_prob * 100.0,
            eff * 100.0
        );
        (rec, eff, conf, r_zh, r_en)
    } else if candidate_eff >= 0.45 || strong_specialist_max >= 0.65 {
        let rec = EnsembleRecommendationKind::SuspiciousSynthetic;
        let eff = candidate_eff.clamp(0.45, 0.695);
        let conf = (eff * 100.0).clamp(45.0, 74.0);
        let r_zh = format!(
            "多模型联合综合合成倾向为 {:.0}%（全图共识 {:.0}% · 局部峰值 {:.0}% · 背景共识 {:.0}%），处于中度疑似区间，建议结合神经局部热力图、ELA 与元数据交叉核验。",
            eff * 100.0,
            global_consensus_prob * 100.0,
            local_peak_prob * 100.0,
            background_consensus_prob * 100.0
        );
        let r_en = format!(
            "Combined synthetic likelihood is {:.0}% (global consensus {:.0}%, local peak {:.0}%, background {:.0}%), falling in a moderately suspicious band; verify with neural local heatmaps, ELA, and metadata.",
            eff * 100.0,
            global_consensus_prob * 100.0,
            local_peak_prob * 100.0,
            background_consensus_prob * 100.0
        );
        (rec, eff, conf, r_zh, r_en)
    } else {
        let rec = EnsembleRecommendationKind::ConsistentAuthentic;
        let eff = candidate_eff.clamp(0.0, 0.449);
        let base_auth = (1.0 - eff) * 100.0;
        let conf = if entries.len() >= 2 {
            (base_auth - max_model_spread * 20.0).clamp(55.0, 98.0)
        } else {
            base_auth.clamp(55.0, 92.0)
        };
        let face_clause_zh = match face_consensus_prob {
            Some(fc) => format!("、人脸区域共识 {:.0}%", fc * 100.0),
            None => String::new(),
        };
        let face_clause_en = match face_consensus_prob {
            Some(fc) => format!(", face consensus {:.0}%", fc * 100.0),
            None => String::new(),
        };
        let r_zh = format!(
            "共 {} 个离线模型在全图（共识 {:.0}%）{}与局部区块（峰值 {:.0}%）上均保持低伪造风险，各模型间最大分歧仅 {:.0}%，整体一致偏向真实拍摄或常规图像。",
            entries.len(),
            global_consensus_prob * 100.0,
            face_clause_zh,
            local_peak_prob * 100.0,
            max_model_spread * 100.0
        );
        let r_en = format!(
            "All {} offline model(s) agree on low synthetic probability across global ({:.0}%){face_clause_en} and local tiles (peak {:.0}%), with max spread {:.0}%, consistently leaning authentic.",
            entries.len(),
            global_consensus_prob * 100.0,
            local_peak_prob * 100.0,
            max_model_spread * 100.0
        );
        (rec, eff, conf, r_zh, r_en)
    };

    // 5. Disagreement explanation note whenever spread >= 0.35 across >= 2 models
    let (disagreement_note_zh, disagreement_note_en) =
        if entries.len() >= 2 && max_model_spread >= 0.35 {
            if lo_entry.specialty == ModelSpecialty::LegacyDiffusion
                && hi_entry.specialty == ModelSpecialty::FrontierModernAi
            {
                (
                    Some(format!(
                        "分歧溯源：{}（{}，{:.0}%）针对 2026 前沿模型（FLUX.2 / Seedream / MJ7）训练，而 {}（{}，{:.0}%）主要覆盖早期扩散模型，对新一代生成器常出现接近 0% 的漏检。",
                        hi_entry.model_name,
                        hi_entry.specialty_zh,
                        hi_entry.effective_prob * 100.0,
                        lo_entry.model_name,
                        lo_entry.specialty_zh,
                        lo_entry.effective_prob * 100.0
                    )),
                    Some(format!(
                        "Disagreement cause: {} ({}, {:.0}%) covers 2026 frontier generators (FLUX.2 / Seedream / MJ7), whereas {} ({}, {:.0}%) targets earlier diffusion models and frequently misses modern generators near 0%.",
                        hi_entry.model_name,
                        hi_entry.specialty_en,
                        hi_entry.effective_prob * 100.0,
                        lo_entry.model_name,
                        lo_entry.specialty_en,
                        lo_entry.effective_prob * 100.0
                    )),
                )
            } else if recommendation == EnsembleRecommendationKind::LocalFaceSwapOrInpaint {
                (
                    Some(format!(
                        "分歧溯源：{} 在局部/人脸视角检出 {:.0}% 高风险，而 {} 综合仅 {:.0}%。局部换脸或重绘仅占画面较小面积，非人脸专精或传统全图模型极易被真实背景稀释。",
                        hi_entry.model_name,
                        hi_entry.effective_prob * 100.0,
                        lo_entry.model_name,
                        lo_entry.effective_prob * 100.0
                    )),
                    Some(format!(
                        "Disagreement cause: {} flagged {:.0}% on local/face views while {} read {:.0}%. Localized face-swaps occupy a small area, causing legacy whole-image models to be diluted by authentic background pixels.",
                        hi_entry.model_name,
                        hi_entry.effective_prob * 100.0,
                        lo_entry.model_name,
                        lo_entry.effective_prob * 100.0
                    )),
                )
            } else if lo_entry.specialty == ModelSpecialty::LegacyDiffusion {
                (
                    Some(format!(
                        "分歧溯源：专精模型 {} 给出 {:.0}%，经典扩散模型 {} 给出 {:.0}%（跨度 {:.0}%）。不同训练年代与架构的检测盲区差异显著，建议优先参考高召回专精模型及画布热力图。",
                        hi_entry.model_name,
                        hi_entry.effective_prob * 100.0,
                        lo_entry.model_name,
                        lo_entry.effective_prob * 100.0,
                        max_model_spread * 100.0
                    )),
                    Some(format!(
                        "Disagreement cause: specialist {} read {:.0}% vs legacy diffusion detector {} at {:.0}% (spread {:.0}%). Prefer high-recall specialist models and visual heatmaps over legacy blind spots.",
                        hi_entry.model_name,
                        hi_entry.effective_prob * 100.0,
                        lo_entry.model_name,
                        lo_entry.effective_prob * 100.0,
                        max_model_spread * 100.0
                    )),
                )
            } else {
                (
                    Some(format!(
                        "模型分歧提示：{}（{:.0}%）与 {}（{:.0}%）相差 {:.0}%，不同骨干网络对压缩、磨皮与局部合成的敏感度存在差异，建议结合画布热力图人工复核。",
                        hi_entry.model_name,
                        hi_entry.effective_prob * 100.0,
                        lo_entry.model_name,
                        lo_entry.effective_prob * 100.0,
                        max_model_spread * 100.0
                    )),
                    Some(format!(
                        "Model spread notice: {} ({:.0}%) and {} ({:.0}%) differ by {:.0}% due to distinct backbones and training distributions; review visual overlays alongside this result.",
                        hi_entry.model_name,
                        hi_entry.effective_prob * 100.0,
                        lo_entry.model_name,
                        lo_entry.effective_prob * 100.0,
                        max_model_spread * 100.0
                    )),
                )
            }
        } else {
            (None, None)
        };

    NeuralEnsembleReport {
        recommendation,
        recommended_confidence,
        effective_ai_probability,
        global_consensus_prob,
        face_consensus_prob,
        local_peak_prob,
        background_consensus_prob,
        local_vs_bg_delta,
        face_detector_used,
        detected_faces: faces,
        local_tiles: tiles,
        model_entries: entries,
        max_model_spread,
        total_inference_ms,
        title_zh: recommendation.label_zh().to_string(),
        title_en: recommendation.label_en().to_string(),
        reason_zh,
        reason_en,
        disagreement_note_zh,
        disagreement_note_en,
    }
}

fn build_summary_strings(
    verdict: AiVerdict,
    confidence: f32,
    detected_tools: &[String],
    has_hard_evidence: bool,
    scores: &AiSignalScores,
    fft_peaks: usize,
) -> (String, String) {
    if has_hard_evidence {
        let tools_str = if detected_tools.is_empty() {
            "AI 生成工具".to_string()
        } else {
            detected_tools.join(" / ")
        };
        let tools_str_en = if detected_tools.is_empty() {
            "an AI generator".to_string()
        } else {
            detected_tools.join(" / ")
        };
        return (
            format!(
                "命中直接溯源硬证据（{}），综合置信度 {:.0}%，可确认为 AI 生成图像。",
                tools_str, confidence
            ),
            format!(
                "Verified hard provenance matched ({}) with {:.0}% confidence, confirming AI generation.",
                tools_str_en, confidence
            ),
        );
    }

    match verdict {
        AiVerdict::LikelyAi => (
            format!(
                "未发现明文 AI 元数据，但频谱（{} 处周期尖峰）与噪声统计显著偏离常规实拍，综合风险 {:.0}%。",
                fft_peaks, confidence
            ),
            format!(
                "No explicit AI metadata found, but spectral ({} periodic peaks) and noise statistics strongly deviate from organic images ({:.0}% score).",
                fft_peaks, confidence
            ),
        ),
        AiVerdict::Suspicious => (
            format!(
                "未检出直接 AI 溯源证据，但部分频域或局部噪声特征存在异常（综合评分 {:.0}%），建议结合频谱图与热力图人工复核。",
                confidence
            ),
            format!(
                "No direct provenance found, though moderate spectral or patch anomalies appeared ({:.0}% score); review the FFT and heatmap overlays.",
                confidence
            ),
        ),
        AiVerdict::LikelyOrganic => {
            if scores.is_graphic_or_low_color {
                (
                    format!(
                        "未检出 AI 溯源标记或隐形水印；图像属于平面图形、索引调色板或透明图标类型，已自动抑制统计误报（评分 {:.0}%）。",
                        confidence
                    ),
                    format!(
                        "No AI provenance or stealth watermark detected; flat graphic, indexed palette, or icon/alpha image safely dampened against statistical false positives ({:.0}% score).",
                        confidence
                    ),
                )
            } else {
                (
                    format!(
                        "未检出 AI 生成元数据、C2PA/国标标识或隐形水印，频谱与噪声分布处于常规图像区间（评分 {:.0}%）。",
                        confidence
                    ),
                    format!(
                        "No AI metadata, C2PA/AIGC credential, or stealth watermark found; spectral and noise metrics lie within normal organic ranges ({:.0}% score).",
                        confidence
                    ),
                )
            }
        }
        AiVerdict::ConfirmedAi => (
            format!("命中直接溯源硬证据，置信度 {:.0}%。", confidence),
            format!("Hard provenance evidence verified ({:.0}% confidence).", confidence),
        ),
    }
}

fn build_caveat_strings(has_hard_evidence: bool, is_graphic: bool) -> (String, String) {
    if has_hard_evidence {
        (
            "说明：当前结论基于文件内直接可核验的溯源元数据、内容凭据或像素隐形水印，属于确定性硬证据；请注意元数据在理论上有被人工注入或二次转存剥离的可能。".to_string(),
            "Note: This verdict rests on directly verifiable embedded provenance, credentials, or a decoded pixel watermark. Keep in mind metadata can theoretically be injected or stripped on re-export.".to_string(),
        )
    } else if is_graphic {
        (
            "说明：本图像为低色数像素画、透明贴图或平面矢量风格，统计频域与噪声特征不适用于此类图像，因此当前结果主要以溯源块与隐形水印核验为准。".to_string(),
            "Note: Statistical noise and FFT heuristics do not apply reliably to low-color pixel art, UI graphics, or transparent sprites, so this check prioritizes provenance chunks and stealth watermarks.".to_string(),
        )
    } else {
        (
            "说明：未发现直接溯源硬证据时，结论仅基于离线 2D 频谱与像素噪声统计推断；截图重压缩、美颜磨皮或大幅缩放都可能影响统计分数，建议结合可视化视图综合判断。".to_string(),
            "Note: Without hard provenance, this result relies on offline 2D FFT and pixel noise statistics. Screenshots, heavy denoising, or aggressive resizing can shift statistical scores, so inspect the visual overlays alongside the score.".to_string(),
        )
    }
}

// ---------------------------------------------------------------------------
// 5. Visual Forensics Overlay Renderers
// ---------------------------------------------------------------------------

#[inline]
fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    let t = t.clamp(0.0, 1.0);
    (a as f32 + (b as f32 - a as f32) * t + 0.5) as u8
}

#[inline]
fn lerp_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    [
        lerp_u8(a[0], b[0], t),
        lerp_u8(a[1], b[1], t),
        lerp_u8(a[2], b[2], t),
    ]
}

fn sample_grid_bilinear(grid: &[f32], gw: usize, gh: usize, u: f32, v: f32) -> f32 {
    if gw == 0 || gh == 0 || grid.len() < gw * gh {
        return 0.0;
    }
    let gx = (u * gw as f32 - 0.5).clamp(0.0, (gw - 1) as f32);
    let gy = (v * gh as f32 - 0.5).clamp(0.0, (gh - 1) as f32);
    let x0 = gx.floor() as usize;
    let y0 = gy.floor() as usize;
    let x1 = (x0 + 1).min(gw - 1);
    let y1 = (y0 + 1).min(gh - 1);
    let tx = gx - x0 as f32;
    let ty = gy - y0 as f32;

    let c00 = grid[y0 * gw + x0];
    let c10 = grid[y0 * gw + x1];
    let c01 = grid[y1 * gw + x0];
    let c11 = grid[y1 * gw + x1];
    let top = c00 + (c10 - c00) * tx;
    let bot = c01 + (c11 - c01) * tx;
    top + (bot - top) * ty
}

fn fft_colormap(v: f32) -> [u8; 3] {
    let t = v.clamp(0.0, 1.0);
    const C0: [u8; 3] = [10, 14, 38]; // deep indigo
    const C1: [u8; 3] = [24, 184, 232]; // electric cyan
    const C2: [u8; 3] = [252, 178, 56]; // warm amber
    const C3: [u8; 3] = [255, 250, 240]; // crisp hot white

    if t < 0.38 {
        lerp_rgb(C0, C1, t / 0.38)
    } else if t < 0.72 {
        lerp_rgb(C1, C2, (t - 0.38) / 0.34)
    } else {
        lerp_rgb(C2, C3, (t - 0.72) / 0.28)
    }
}

/// Renders one of the 3 visual forensics overlays (`PatchHeatmap`, `NoiseResidual`, `FftSpectrum`).
pub fn render_ai_visual_overlay(
    buf: &RgbaImageBuffer,
    report: &AiDetectionReport,
    mode: AiCanvasVisualMode,
) -> RgbaImageBuffer {
    match mode {
        AiCanvasVisualMode::PatchHeatmap => render_patch_heatmap(buf, report),
        AiCanvasVisualMode::NoiseResidual => render_noise_residual(buf),
        AiCanvasVisualMode::FftSpectrum => render_fft_spectrum(report),
    }
}

fn render_patch_heatmap(buf: &RgbaImageBuffer, report: &AiDetectionReport) -> RgbaImageBuffer {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w == 0 || h == 0 || buf.pixels.len() < w * h * 4 {
        return RgbaImageBuffer::new_transparent(buf.width, buf.height);
    }

    let mut out = RgbaImageBuffer::new_transparent(buf.width, buf.height);
    const SLATE: [u8; 3] = [18, 24, 38];
    const CALM_TINT: [u8; 3] = [36, 138, 168];
    const AMBER: [u8; 3] = [250, 184, 62];
    const CORAL: [u8; 3] = [244, 82, 92];

    let gw = report.patch_grid_w;
    let gh = report.patch_grid_h;
    let inv_w = 1.0 / (w as f32);
    let inv_h = 1.0 / (h as f32);

    for y in 0..h {
        let v = (y as f32 + 0.5) * inv_h;
        for x in 0..w {
            let u = (x as f32 + 0.5) * inv_w;
            let off = (y * w + x) * 4;
            let a = buf.pixels[off + 3] as f32 / 255.0;
            // Composite transparent source onto slate, then dim ~52% toward deep slate
            let src_r = (buf.pixels[off] as f32 * a + SLATE[0] as f32 * (1.0 - a)) as u8;
            let src_g = (buf.pixels[off + 1] as f32 * a + SLATE[1] as f32 * (1.0 - a)) as u8;
            let src_b = (buf.pixels[off + 2] as f32 * a + SLATE[2] as f32 * (1.0 - a)) as u8;
            let base = lerp_rgb([src_r, src_g, src_b], SLATE, 0.52);

            let score = sample_grid_bilinear(&report.patch_scores, gw, gh, u, v).clamp(0.0, 1.0);
            let final_rgb = if score > 0.45 {
                let t = ((score - 0.45) / 0.55).clamp(0.0, 1.0);
                let heat = lerp_rgb(AMBER, CORAL, t);
                let alpha = 0.28 + 0.54 * t;
                lerp_rgb(base, heat, alpha)
            } else {
                let t = (score / 0.45).clamp(0.0, 1.0);
                lerp_rgb(base, CALM_TINT, t * 0.14)
            };

            out.pixels[off] = final_rgb[0];
            out.pixels[off + 1] = final_rgb[1];
            out.pixels[off + 2] = final_rgb[2];
            out.pixels[off + 3] = 255;
        }
    }
    out
}

fn render_noise_residual(buf: &RgbaImageBuffer) -> RgbaImageBuffer {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w == 0 || h == 0 || buf.pixels.len() < w * h * 4 {
        return RgbaImageBuffer::new_transparent(buf.width, buf.height);
    }

    let mut out = RgbaImageBuffer::new_transparent(buf.width, buf.height);
    const CHARCOAL: [u8; 3] = [12, 18, 30];
    const CYAN: [u8; 3] = [46, 226, 242];
    const WHITE: [u8; 3] = [248, 252, 255];

    let px = &buf.pixels;
    for y in 0..h {
        let y_up = y.saturating_sub(1);
        let y_dn = (y + 1).min(h - 1);
        for x in 0..w {
            let x_l = x.saturating_sub(1);
            let x_r = (x + 1).min(w - 1);
            let c_off = (y * w + x) * 4;
            let l_off = (y * w + x_l) * 4;
            let r_off = (y * w + x_r) * 4;
            let u_off = (y_up * w + x) * 4;
            let d_off = (y_dn * w + x) * 4;

            let mut max_res = 0.0f32;
            for ch in 0..3 {
                let lap = (4 * px[c_off + ch] as i32
                    - px[l_off + ch] as i32
                    - px[r_off + ch] as i32
                    - px[u_off + ch] as i32
                    - px[d_off + ch] as i32)
                    .abs() as f32
                    * 0.25;
                if lap > max_res {
                    max_res = lap;
                }
            }

            let alpha_scale = px[c_off + 3] as f32 / 255.0;
            let amp = ((max_res * 7.5 / 255.0) * alpha_scale)
                .clamp(0.0, 1.0)
                .powf(0.75);

            let rgb = if amp < 0.65 {
                lerp_rgb(CHARCOAL, CYAN, amp / 0.65)
            } else {
                lerp_rgb(CYAN, WHITE, (amp - 0.65) / 0.35)
            };

            out.pixels[c_off] = rgb[0];
            out.pixels[c_off + 1] = rgb[1];
            out.pixels[c_off + 2] = rgb[2];
            out.pixels[c_off + 3] = 255;
        }
    }
    out
}

fn render_fft_spectrum(report: &AiDetectionReport) -> RgbaImageBuffer {
    const OUT_DIM: u32 = 512;
    let dim = OUT_DIM as usize;
    let mut out = RgbaImageBuffer::new_transparent(OUT_DIM, OUT_DIM);

    let n = report.fft_size;
    let has_fft = n > 0 && report.fft_log_magnitude.len() >= n * n;
    let inv_dim = 1.0 / (dim as f32);

    for y in 0..dim {
        let v = (y as f32 + 0.5) * inv_dim;
        for x in 0..dim {
            let u = (x as f32 + 0.5) * inv_dim;
            let mag = if has_fft {
                sample_grid_bilinear(&report.fft_log_magnitude, n, n, u, v)
            } else {
                0.0
            };
            let mut rgb = fft_colormap(mag);

            // Subtle DC center crosshair
            if x == dim / 2 || y == dim / 2 {
                rgb = lerp_rgb(rgb, [180, 232, 255], 0.22);
            }

            let off = (y * dim + x) * 4;
            out.pixels[off] = rgb[0];
            out.pixels[off + 1] = rgb[1];
            out.pixels[off + 2] = rgb[2];
            out.pixels[off + 3] = 255;
        }
    }

    // Draw subtle amber target rings around top off-center periodic spike coordinates
    if has_fft {
        let scale = dim as f32 / n as f32;
        const RING_COLOR: [u8; 3] = [255, 206, 84];
        const RING_R: f32 = 11.0;
        const RING_HALF_W: f32 = 1.6;

        for &(px, py) in &report.fft_peak_coords {
            let cx = (px as f32 + 0.5) * scale;
            let cy = (py as f32 + 0.5) * scale;
            let x0 = ((cx - RING_R - 3.0).floor() as isize).max(0) as usize;
            let x1 = ((cx + RING_R + 3.0).ceil() as isize).min((dim - 1) as isize) as usize;
            let y0 = ((cy - RING_R - 3.0).floor() as isize).max(0) as usize;
            let y1 = ((cy + RING_R + 3.0).ceil() as isize).min((dim - 1) as isize) as usize;

            for y in y0..=y1 {
                for x in x0..=x1 {
                    let dist = ((x as f32 + 0.5 - cx).hypot(y as f32 + 0.5 - cy) - RING_R).abs();
                    if dist <= RING_HALF_W + 1.0 {
                        let cov = (1.0 - (dist - RING_HALF_W).max(0.0)).clamp(0.0, 1.0) * 0.88;
                        let off = (y * dim + x) * 4;
                        let cur = [out.pixels[off], out.pixels[off + 1], out.pixels[off + 2]];
                        let blended = lerp_rgb(cur, RING_COLOR, cov);
                        out.pixels[off] = blended[0];
                        out.pixels[off + 1] = blended[1];
                        out.pixels[off + 2] = blended[2];
                    }
                }
            }
        }
    }

    out
}

// ---------------------------------------------------------------------------
// 6. Trace Stripping & Report Formatting
// ---------------------------------------------------------------------------

fn is_ai_trace_text_entry(entry: &TextEntry, all_entries: &[TextEntry]) -> bool {
    let kw = entry.keyword.to_ascii_lowercase();
    if matches!(
        kw.as_str(),
        "parameters"
            | "prompt"
            | "workflow"
            | "aigc"
            | "invokeai_metadata"
            | "sd-metadata"
            | "fooocus_scheme"
            | "sui_image_params"
            | "dream"
            | "generation_data"
            | "comfyui"
    ) {
        return true;
    }

    let txt = entry.text.trim();
    let txt_low = txt.to_ascii_lowercase();

    // National AIGC JSON inside any text chunk
    if txt.starts_with('{')
        && (txt_low.contains("\"contentproducer\"") || txt_low.contains("\"produceid\""))
    {
        return true;
    }

    // XMP containing C2PA or AI declarations
    if kw.contains("xmp")
        && (txt_low.contains("c2pa")
            || txt_low.contains("trainedalgorithmicmedia")
            || txt_low.contains("digitalsourcetype")
            || detect_generator_name(&txt_low).is_some())
    {
        return true;
    }

    // Software / Author / Comment / Description / Title / Source with AI markers
    let has_novelai_sw = all_entries.iter().any(|e| {
        e.keyword.eq_ignore_ascii_case("Software")
            && e.text.to_ascii_lowercase().contains("novelai")
    });

    if matches!(
        kw.as_str(),
        "software" | "author" | "creator" | "comment" | "description" | "title" | "source" | "usercomment"
    ) {
        if has_novelai_sw && matches!(kw.as_str(), "description" | "comment" | "title" | "source") {
            return true;
        }
        if txt_low.contains("novelai")
            || txt_low.contains("comfyui")
            || txt_low.contains("automatic1111")
            || txt_low.contains("stable diffusion")
            || txt_low.contains("invokeai")
            || txt_low.contains("midjourney")
            || txt_low.contains("fooocus")
            || txt_low.contains("swarmui")
            || txt_low.contains("draw things")
            || txt_low.contains("diffusionbee")
            || txt_low.contains("civitai")
            || txt_low.contains("tensorart")
            || txt_low.contains("--v ")
            || txt_low.contains("--ar ")
            || txt_low.contains("job id:")
        {
            return true;
        }
        if txt.starts_with('{')
            && (txt_low.contains("\"prompt\"")
                || txt_low.contains("\"steps\"")
                || txt_low.contains("\"uc\"")
                || txt_low.contains("\"sampler\"")
                || txt_low.contains("\"fooocus_scheme\"")
                || txt_low.contains("\"sui_image_params\""))
        {
            return true;
        }
    }

    false
}

/// Removes all AI metadata text chunks, C2PA `caBX` chunks, and optionally clears
/// Alpha-channel `Stealth PNGInfo` invisible watermarks (`alpha 254 -> 255`) while
/// preserving visible RGB pixels bit-exact and keeping true transparency (`< 254`) intact.
pub fn strip_all_ai_traces(
    doc: &PngDocument,
    also_clear_stealth_alpha: bool,
) -> Result<(PngDocument, AiStripSummary), CoreError> {
    let orig_bytes = document_disk_bytes(doc);
    let entries = extract_text_entries(doc);

    let ai_text_ids: HashSet<ChunkId> = entries
        .iter()
        .filter(|e| is_ai_trace_text_entry(e, &entries))
        .map(|e| e.chunk_id)
        .collect();

    let mut cleaned = doc.clone();
    let mut removed_text_chunks = 0usize;
    let mut removed_cabx_chunks = 0usize;
    let mut cleared_stealth_pixels = 0usize;

    cleaned.chunks.retain(|chunk| {
        if is_cabx_chunk(chunk.chunk_type) {
            removed_cabx_chunks += 1;
            return false;
        }
        if matches!(
            chunk.chunk_type,
            ChunkType::TEXT | ChunkType::ZTXT | ChunkType::ITXT
        ) && ai_text_ids.contains(&chunk.id)
        {
            removed_text_chunks += 1;
            return false;
        }
        true
    });

    if also_clear_stealth_alpha {
        if let Some(ihdr) = parse_ihdr(&cleaned) {
            if ihdr.color_type == ColorType::Rgba && ihdr.bit_depth == 8 {
                if let Ok(decoded) = decode_document(&cleaned, &PreviewOptions::default()) {
                    if let Some(stealth) = detect_stealth_watermark(&decoded.image) {
                        if stealth.alpha_channel {
                            let mut pixels = decoded.image.pixels;
                            for px in pixels.chunks_exact_mut(4) {
                                if px[3] == 254 {
                                    px[3] = 255;
                                    cleared_stealth_pixels += 1;
                                }
                            }
                            if cleared_stealth_pixels > 0 {
                                let mut new_ihdr = ihdr;
                                new_ihdr.interlace = 0;
                                let stride = (new_ihdr.width as usize) * 4;
                                let rows: Vec<Vec<u8>> = (0..new_ihdr.height as usize)
                                    .map(|y| pixels[y * stride..(y + 1) * stride].to_vec())
                                    .collect();
                                let new_idat_data = encode_scanlines_to_idat(
                                    &new_ihdr,
                                    &rows,
                                    6,
                                    &FilterStrategy::AdaptiveMinSum,
                                )?;

                                // Update IHDR if interlace changed from Adam7 to 0
                                if ihdr.interlace != 0 {
                                    if let Some(ihdr_chunk) = cleaned
                                        .chunks
                                        .iter_mut()
                                        .find(|c| c.chunk_type == ChunkType::IHDR)
                                    {
                                        ihdr_chunk.data = new_ihdr.to_bytes().to_vec();
                                        refresh_chunk_crc(ihdr_chunk);
                                    }
                                }

                                let first_idat_pos = cleaned
                                    .chunks
                                    .iter()
                                    .position(|c| c.chunk_type == ChunkType::IDAT);
                                cleaned.chunks.retain(|c| c.chunk_type != ChunkType::IDAT);
                                let new_idat =
                                    build_chunk(&mut cleaned, ChunkType::IDAT, new_idat_data);
                                match first_idat_pos {
                                    Some(pos) => cleaned
                                        .chunks
                                        .insert(pos.min(cleaned.chunks.len()), new_idat),
                                    None => {
                                        let iend = cleaned
                                            .chunks
                                            .iter()
                                            .position(|c| c.chunk_type == ChunkType::IEND)
                                            .unwrap_or(cleaned.chunks.len());
                                        cleaned.chunks.insert(iend, new_idat);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let new_bytes = document_disk_bytes(&cleaned);
    let bytes_saved = orig_bytes.saturating_sub(new_bytes);

    Ok((
        cleaned,
        AiStripSummary {
            removed_text_chunks,
            removed_cabx_chunks,
            cleared_stealth_pixels,
            bytes_saved,
        },
    ))
}

/// Formats a clean, plain-language clipboard summary of an `AiDetectionReport` (zero `!`/`！`).
pub fn format_ai_report_summary(report: &AiDetectionReport, is_zh: bool) -> String {
    let mut lines = Vec::new();
    let fmt_label = report.source_format.label();
    if is_zh {
        lines.push("LovelyPNG · AI 生成图像检测报告".to_string());
        lines.push(format!("图像格式：{fmt_label}"));
        lines.push(format!(
            "判定结论：{}（综合置信度 {:.0}%）",
            report.verdict.label_zh(),
            report.confidence
        ));
        if !report.detected_tools.is_empty() {
            lines.push(format!("识别来源：{}", report.detected_tools.join(" / ")));
        }
        if let Some(ref nr) = report.neural_result {
            let safe_name = sanitize_snippet(&nr.model_name, 80);
            lines.push(format!(
                "神经模型：{safe_name}（AI {:.1}% · 实拍 {:.1}% · {}x TTA · {}ms）",
                nr.ai_probability.clamp(0.0, 1.0) * 100.0,
                nr.real_probability.clamp(0.0, 1.0) * 100.0,
                nr.tta_crops,
                nr.inference_ms
            ));
        }
        lines.push(format!("摘要：{}", report.summary_zh));
        lines.push(format!(
            "分项评分：溯源 {:.0} · 2D 频谱 {:.0} · 噪声残差 {:.0} · 局部一致性 {:.0} · 尺寸编码 {:.0}",
            report.scores.provenance_score,
            report.scores.spectral_fft_score,
            report.scores.noise_residual_score,
            report.scores.patch_consistency_score,
            report.scores.codec_fingerprint_score
        ));
        if !report.evidence.is_empty() {
            lines.push("关键证据：".to_string());
            for item in &report.evidence {
                lines.push(format!("- {}：{}", item.title_zh, item.detail_zh));
            }
        }
        lines.push(report.caveat_zh.clone());
    } else {
        lines.push("LovelyPNG · AI Generated Image Detection Report".to_string());
        lines.push(format!("Source Format: {fmt_label}"));
        lines.push(format!(
            "Verdict: {} (Confidence {:.0}%)",
            report.verdict.label_en(),
            report.confidence
        ));
        if !report.detected_tools.is_empty() {
            lines.push(format!("Detected Tools: {}", report.detected_tools.join(" / ")));
        }
        if let Some(ref nr) = report.neural_result {
            let safe_name = sanitize_snippet(&nr.model_name, 80);
            lines.push(format!(
                "Neural Model: {safe_name} (AI {:.1}% · Real {:.1}% · {}x TTA · {}ms)",
                nr.ai_probability.clamp(0.0, 1.0) * 100.0,
                nr.real_probability.clamp(0.0, 1.0) * 100.0,
                nr.tta_crops,
                nr.inference_ms
            ));
        }
        lines.push(format!("Summary: {}", report.summary_en));
        lines.push(format!(
            "Signal Scores: Provenance {:.0} · 2D FFT {:.0} · Noise Residual {:.0} · Patch Consistency {:.0} · Resolution/Codec {:.0}",
            report.scores.provenance_score,
            report.scores.spectral_fft_score,
            report.scores.noise_residual_score,
            report.scores.patch_consistency_score,
            report.scores.codec_fingerprint_score
        ));
        if !report.evidence.is_empty() {
            lines.push("Key Evidence:".to_string());
            for item in &report.evidence {
                lines.push(format!("- {}: {}", item.title_en, item.detail_en));
            }
        }
        lines.push(report.caveat_en.clone());
    }

    // Enforce zero exclamation marks even if embedded metadata contained any
    lines
        .join("\n")
        .replace('!', ".")
        .replace('！', "。")
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::build_png_document_from_rgba;
    use crate::metadata::make_text_chunk;
    use crate::samples::generate_sample_png;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Write;

    fn assert_no_exclamation_in_report(report: &AiDetectionReport) {
        let check = |s: &str, field: &str| {
            assert!(
                !s.contains('!') && !s.contains('！'),
                "Unexpected exclamation mark in {field}: {s}"
            );
        };
        check(report.verdict.label_zh(), "verdict.label_zh");
        check(report.verdict.label_en(), "verdict.label_en");
        check(&report.summary_zh, "summary_zh");
        check(&report.summary_en, "summary_en");
        check(&report.caveat_zh, "caveat_zh");
        check(&report.caveat_en, "caveat_en");
        for item in &report.evidence {
            check(&item.title_zh, "evidence.title_zh");
            check(&item.title_en, "evidence.title_en");
            check(&item.detail_zh, "evidence.detail_zh");
            check(&item.detail_en, "evidence.detail_en");
            check(&item.explain_zh, "evidence.explain_zh");
            check(&item.explain_en, "evidence.explain_en");
        }
        check(&format_ai_report_summary(report, true), "format_zh");
        check(&format_ai_report_summary(report, false), "format_en");
        for mode in [
            AiCanvasVisualMode::PatchHeatmap,
            AiCanvasVisualMode::NoiseResidual,
            AiCanvasVisualMode::FftSpectrum,
        ] {
            check(mode.label_zh(), "mode.label_zh");
            check(mode.label_en(), "mode.label_en");
            check(mode.guide_zh(), "mode.guide_zh");
            check(mode.guide_en(), "mode.guide_en");
        }
    }

    fn make_clean_rgba_doc(w: u32, h: u32, pixels: &[u8]) -> PngDocument {
        build_png_document_from_rgba(w, h, pixels, 6, None).unwrap()
    }

    fn embed_stealth_alpha_bits(pixels: &mut [u8], w: usize, h: usize, payload_bytes: &[u8]) {
        let mut x = 0usize;
        let mut y = 0usize;
        for &byte in payload_bytes {
            for bit_idx in (0..8).rev() {
                let bit = (byte >> bit_idx) & 1;
                let off = (y * w + x) * 4;
                pixels[off + 3] = if bit == 1 { 255 } else { 254 };
                y += 1;
                if y >= h {
                    y = 0;
                    x += 1;
                }
            }
        }
    }

    #[test]
    fn built_in_ai_artwork_confirmed_and_strippable() {
        let doc = generate_sample_png("ai_artwork").unwrap();
        let dec = decode_document(&doc, &PreviewOptions::default()).unwrap();
        let report = detect_ai_image(&doc, Some(&dec.image));

        assert_eq!(report.verdict, AiVerdict::ConfirmedAi);
        assert!(report.has_hard_evidence);
        assert!(report.confidence >= 96.0);
        assert!(report.ai_metadata.is_some());
        assert!(report
            .detected_tools
            .iter()
            .any(|t| t.contains("ComfyUI")));
        assert!(report
            .evidence
            .iter()
            .any(|e| e.kind == AiEvidenceKind::HardMetadata && e.chunk_index.is_some()));
        assert_no_exclamation_in_report(&report);

        let (cleaned, summary) = strip_all_ai_traces(&doc, false).unwrap();
        assert!(summary.removed_text_chunks >= 4);
        assert!(summary.bytes_saved > 0);
        let after = detect_ai_image(&cleaned, Some(&dec.image));
        assert!(!after.has_hard_evidence);
        assert!(after.ai_metadata.is_none());
    }

    #[test]
    fn built_in_clean_samples_have_zero_false_positives() {
        for sample_id in ["studio_demo", "pixel_palette", "bouncing_apng"] {
            let doc = generate_sample_png(sample_id).unwrap();
            let dec = decode_document(&doc, &PreviewOptions::default()).unwrap();
            let report = detect_ai_image(&doc, Some(&dec.image));
            assert_eq!(
                report.verdict,
                AiVerdict::LikelyOrganic,
                "Expected LikelyOrganic for {sample_id}, got {:?} (conf={:.1}, scores={:?})",
                report.verdict,
                report.confidence,
                report.scores
            );
            assert!(!report.has_hard_evidence);
            assert_no_exclamation_in_report(&report);
        }
    }

    #[test]
    fn synthetic_c2pa_cabx_confirms_ai() {
        let pixels = vec![120u8; 64 * 64 * 4];
        let mut doc = make_clean_rgba_doc(64, 64, &pixels);
        let cabx_payload = b"jumb\x00\x00c2pa.claim\x00claim_generator: OpenAI / DALL-E 3\x00digitalSourceType: http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia".to_vec();
        let iend_idx = doc
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::IEND)
            .unwrap();
        doc.insert_chunk(iend_idx, ChunkType::new(*b"caBX"), cabx_payload)
            .unwrap();

        let report = detect_ai_image(&doc, None);
        assert_eq!(report.verdict, AiVerdict::ConfirmedAi);
        assert!(report.has_hard_evidence);
        let c2pa = report.c2pa.as_ref().expect("c2pa should be populated");
        assert!(c2pa.has_cabx_chunk);
        assert_eq!(
            c2pa.digital_source_type.as_deref(),
            Some("trainedAlgorithmicMedia")
        );
        assert!(c2pa
            .claim_generator
            .as_deref()
            .is_some_and(|g| g.contains("OpenAI")));
        assert!(c2pa.chunk_index.is_some());
        assert_no_exclamation_in_report(&report);

        let (cleaned, summary) = strip_all_ai_traces(&doc, false).unwrap();
        assert_eq!(summary.removed_cabx_chunks, 1);
        let after = detect_ai_image(&cleaned, None);
        assert!(after.c2pa.is_none());
        assert!(!after.has_hard_evidence);
    }

    #[test]
    fn synthetic_national_standard_aigc_chunk_confirms_ai() {
        let pixels = vec![180u8; 64 * 64 * 4];
        let mut doc = make_clean_rgba_doc(64, 64, &pixels);
        let aigc_json = r#"{"Label":"1","ContentProducer":"豆包 Doubao AIGC","ProduceID":"DB-2026-000188"}"#;
        let chunk = make_text_chunk(&mut doc, "AIGC", aigc_json);
        let iend_idx = doc
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::IEND)
            .unwrap();
        doc.chunks.insert(iend_idx, chunk);

        let report = detect_ai_image(&doc, None);
        assert_eq!(report.verdict, AiVerdict::ConfirmedAi);
        assert!(report.has_hard_evidence);
        let aigc = report
            .national_aigc
            .as_ref()
            .expect("national_aigc should be populated");
        assert_eq!(aigc.label.as_deref(), Some("1"));
        assert_eq!(aigc.content_producer.as_deref(), Some("豆包 Doubao AIGC"));
        assert_eq!(aigc.produce_id.as_deref(), Some("DB-2026-000188"));
        assert!(aigc.chunk_index.is_some());
        assert!(report.detected_tools.iter().any(|t| t.contains("豆包")));
        assert_no_exclamation_in_report(&report);

        let (cleaned, summary) = strip_all_ai_traces(&doc, false).unwrap();
        assert_eq!(summary.removed_text_chunks, 1);
        let after = detect_ai_image(&cleaned, None);
        assert!(after.national_aigc.is_none());
        assert!(!after.has_hard_evidence);
    }

    #[test]
    fn synthetic_novelai_stealth_pngcomp_decoded_and_erased_cleanly() {
        let w = 128usize;
        let h = 128usize;
        let mut pixels = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 4;
                pixels[off] = ((x * 2) & 0xFF) as u8;
                pixels[off + 1] = ((y * 2) & 0xFF) as u8;
                pixels[off + 2] = (((x + y) * 3) & 0xFF) as u8;
                // Keep one truly semi-transparent pixel at the bottom-right corner to verify preservation
                pixels[off + 3] = if x == w - 1 && y == h - 1 { 120 } else { 255 };
            }
        }
        let original_rgb: Vec<[u8; 3]> = pixels
            .chunks_exact(4)
            .map(|c| [c[0], c[1], c[2]])
            .collect();

        // Build real GZIP-compressed NovelAI stealth_pngcomp payload (0 text chunks)
        let secret_json = r#"{"Description":"moonlit crystal garden","Software":"NovelAI","Comment":"{\"steps\":28,\"sampler\":\"k_euler_ancestral\",\"uc\":\"lowres, bad anatomy\",\"seed\":12345678}"}"#;
        let mut gz = GzEncoder::new(Vec::new(), Compression::default());
        gz.write_all(secret_json.as_bytes()).unwrap();
        let compressed = gz.finish().unwrap();

        let mut stream = Vec::new();
        stream.extend_from_slice(b"stealth_pngcomp");
        let bit_len = (compressed.len() as u32) * 8;
        stream.extend_from_slice(&bit_len.to_be_bytes());
        stream.extend_from_slice(&compressed);

        embed_stealth_alpha_bits(&mut pixels, w, h, &stream);
        let doc = make_clean_rgba_doc(w as u32, h as u32, &pixels);
        assert!(extract_text_entries(&doc).is_empty());

        let report = detect_ai_image(&doc, None);
        assert_eq!(report.verdict, AiVerdict::ConfirmedAi);
        assert!(report.has_hard_evidence);
        let stealth = report
            .stealth_watermark
            .as_ref()
            .expect("stealth_pngcomp should be decoded");
        assert_eq!(stealth.mode, "stealth_pngcomp");
        assert!(stealth.compressed);
        assert!(stealth.alpha_channel);
        assert_eq!(stealth.decoded_text, secret_json);
        assert_no_exclamation_in_report(&report);

        // Strip with also_clear_stealth_alpha = true
        let (cleaned, summary) = strip_all_ai_traces(&doc, true).unwrap();
        assert!(summary.cleared_stealth_pixels > 0);

        let cleaned_dec = decode_document(&cleaned, &PreviewOptions::default()).unwrap();
        // Verify RGB stayed 100% bit-exact and semi-transparent pixel (alpha=120) remained untouched
        let cleaned_rgb: Vec<[u8; 3]> = cleaned_dec
            .image
            .pixels
            .chunks_exact(4)
            .map(|c| [c[0], c[1], c[2]])
            .collect();
        assert_eq!(cleaned_rgb, original_rgb);
        assert_eq!(
            cleaned_dec.image.get_pixel((w - 1) as u32, (h - 1) as u32).unwrap()[3],
            120
        );

        let after = detect_ai_image(&cleaned, Some(&cleaned_dec.image));
        assert!(after.stealth_watermark.is_none());
        assert!(!after.has_hard_evidence);
    }

    #[test]
    fn periodic_checkerboard_detected_by_2d_fft_and_overlays_render_cleanly() {
        let w = 256usize;
        let h = 256usize;
        let mut pixels = vec![0u8; w * h * 4];

        // Rich multi-tone scene base + periodic 4x4 diagonal upsampler checkerboard ripple
        for y in 0..h {
            for x in 0..w {
                let fx = x as f32;
                let fy = y as f32;
                let base_r = 90.0 + 70.0 * (fx / 256.0) + 25.0 * (fy * 0.03).sin();
                let base_g = 80.0 + 60.0 * (fy / 256.0) + 20.0 * (fx * 0.025).cos();
                let base_b = 110.0 + 50.0 * ((fx + fy) / 512.0);
                // Strong off-axis periodic upsampler wave (kx = 32, ky = 32 -> 8px period diagonal)
                let wave = 34.0
                    * ((2.0 * PI * fx / 8.0).cos() * (2.0 * PI * fy / 8.0).cos())
                    + 22.0 * ((2.0 * PI * fx / 4.0).cos() * (2.0 * PI * fy / 4.0).cos());
                let off = (y * w + x) * 4;
                pixels[off] = (base_r + wave).clamp(0.0, 255.0) as u8;
                pixels[off + 1] = (base_g + wave).clamp(0.0, 255.0) as u8;
                pixels[off + 2] = (base_b + wave).clamp(0.0, 255.0) as u8;
                pixels[off + 3] = 255;
            }
        }

        let doc = make_clean_rgba_doc(w as u32, h as u32, &pixels);
        let buf = RgbaImageBuffer::from_raw(w as u32, h as u32, pixels).unwrap();
        let report = detect_ai_image(&doc, Some(&buf));

        assert_eq!(report.fft_size, 256);
        assert_eq!(report.fft_log_magnitude.len(), 256 * 256);
        assert!(
            !report.fft_peak_coords.is_empty(),
            "Expected off-center FFT spikes on periodic checkerboard image"
        );
        assert!(report.scores.spectral_fft_score >= 45.0);
        assert_no_exclamation_in_report(&report);

        // Render all 3 visual overlays cleanly without panic
        let heat = render_ai_visual_overlay(&buf, &report, AiCanvasVisualMode::PatchHeatmap);
        assert_eq!((heat.width, heat.height), (256, 256));
        assert_eq!(heat.pixels.len(), 256 * 256 * 4);

        let noise = render_ai_visual_overlay(&buf, &report, AiCanvasVisualMode::NoiseResidual);
        assert_eq!((noise.width, noise.height), (256, 256));
        assert_eq!(noise.pixels.len(), 256 * 256 * 4);

        let fft_img = render_ai_visual_overlay(&buf, &report, AiCanvasVisualMode::FftSpectrum);
        assert_eq!((fft_img.width, fft_img.height), (512, 512));
        assert_eq!(fft_img.pixels.len(), 512 * 512 * 4);
    }

    #[test]
    fn stealth_rgbcomp_camera_exif_and_1024_latency_budget() {
        // 1. Stealth RGB compressed watermark (stealth_rgbcomp)
        let w = 96usize;
        let h = 96usize;
        let mut pixels = vec![140u8; w * h * 4];
        for px in pixels.chunks_exact_mut(4) {
            px[3] = 255;
        }
        let secret = r#"{"prompt":"serene mountain temple","steps":20,"sampler":"euler"}"#;
        let mut gz = GzEncoder::new(Vec::new(), Compression::default());
        gz.write_all(secret.as_bytes()).unwrap();
        let comp = gz.finish().unwrap();
        let mut stream = Vec::new();
        stream.extend_from_slice(b"stealth_rgbcomp");
        stream.extend_from_slice(&((comp.len() as u32) * 8).to_be_bytes());
        stream.extend_from_slice(&comp);

        let mut x = 0usize;
        let mut y = 0usize;
        let mut ch = 0usize;
        for &byte in &stream {
            for bit_idx in (0..8).rev() {
                let bit = (byte >> bit_idx) & 1;
                let off = (y * w + x) * 4 + ch;
                pixels[off] = (pixels[off] & !1) | bit;
                ch += 1;
                if ch >= 3 {
                    ch = 0;
                    y += 1;
                    if y >= h {
                        y = 0;
                        x += 1;
                    }
                }
            }
        }
        let doc = make_clean_rgba_doc(w as u32, h as u32, &pixels);
        let report = detect_ai_image(&doc, None);
        assert_eq!(report.verdict, AiVerdict::ConfirmedAi);
        let sw = report.stealth_watermark.as_ref().unwrap();
        assert_eq!(sw.mode, "stealth_rgbcomp");
        assert!(!sw.alpha_channel);
        assert!(sw.compressed);
        assert_eq!(sw.decoded_text, secret);
        assert_no_exclamation_in_report(&report);

        // 2. Non-AI C2PA (digitalCapture) must NOT falsely confirm AI
        let mut cam_doc = make_clean_rgba_doc(64, 64, &vec![128u8; 64 * 64 * 4]);
        let iend_idx = cam_doc
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::IEND)
            .unwrap();
        cam_doc
            .insert_chunk(
                iend_idx,
                ChunkType::new(*b"caBX"),
                b"jumb\x00c2pa.claim\x00Leica Camera AG\x00digitalCapture".to_vec(),
            )
            .unwrap();
        let cam_report = detect_ai_image(&cam_doc, None);
        assert!(!cam_report.has_hard_evidence);
        assert_eq!(cam_report.verdict, AiVerdict::LikelyOrganic);
        assert!(cam_report.c2pa.is_some());
        assert_no_exclamation_in_report(&cam_report);

        // 3. 1024x1024 pre-decoded buffer runs cleanly and fast
        let big_w = 1024u32;
        let big_h = 1024u32;
        let mut big_px = vec![0u8; (big_w * big_h * 4) as usize];
        let mut seed = 0x1234_5678u32;
        for px in big_px.chunks_exact_mut(4) {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let n = (seed >> 24) as u8;
            px[0] = 110u8.saturating_add(n & 0x1F);
            px[1] = 120u8.saturating_add((n >> 1) & 0x1F);
            px[2] = 130u8.saturating_add((n >> 2) & 0x1F);
            px[3] = 255;
        }
        let mut big_doc = PngDocument::new_empty();
        let ihdr = IhdrInfo {
            width: big_w,
            height: big_h,
            bit_depth: 8,
            color_type: ColorType::Rgba,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        big_doc
            .insert_chunk(0, ChunkType::IHDR, ihdr.to_bytes().to_vec())
            .unwrap();
        big_doc.insert_chunk(1, ChunkType::IEND, Vec::new()).unwrap();
        let big_buf = RgbaImageBuffer::from_raw(big_w, big_h, big_px).unwrap();
        let t0 = std::time::Instant::now();
        let big_report = detect_ai_image(&big_doc, Some(&big_buf));
        let elapsed_ms = t0.elapsed().as_millis();
        assert!(
            elapsed_ms < 2500,
            "1024x1024 detection unexpectedly slow: {elapsed_ms}ms"
        );
        assert_eq!(big_report.fft_size, 256);
        assert_eq!(big_report.patch_grid_w, 24);
        assert_eq!(big_report.patch_grid_h, 24);
        assert_no_exclamation_in_report(&big_report);
    }

    fn make_jpeg_with_segments(segments: &[(u8, &[u8])]) -> Vec<u8> {
        let mut out = vec![0xFF, 0xD8]; // SOI
        for &(marker, payload) in segments {
            out.push(0xFF);
            out.push(marker);
            let len = (payload.len() + 2) as u16;
            out.extend_from_slice(&len.to_be_bytes());
            out.extend_from_slice(payload);
        }
        out.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x04, 0x00, 0x00]); // SOS
        out.extend_from_slice(&[0xFF, 0xD9]); // EOI
        out
    }

    fn make_webp_with_chunks(chunks: &[([u8; 4], &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(b"WEBP");
        for (fourcc, payload) in chunks {
            body.extend_from_slice(fourcc);
            body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            body.extend_from_slice(payload);
            if payload.len() % 2 == 1 {
                body.push(0);
            }
        }
        let mut out = Vec::with_capacity(8 + body.len());
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    fn make_minimal_tiff_exif_le(ascii_tags: &[(u16, &str)], short_tags: &[(u16, u16)]) -> Vec<u8> {
        let mut tiff = Vec::new();
        tiff.extend_from_slice(b"II");
        tiff.extend_from_slice(&42u16.to_le_bytes());
        tiff.extend_from_slice(&8u32.to_le_bytes()); // IFD0 offset = 8

        let total_entries = ascii_tags.len() + short_tags.len();
        tiff.extend_from_slice(&(total_entries as u16).to_le_bytes());

        // Data area begins right after IFD0 (2 + 12*N + 4)
        let mut data_area = Vec::new();
        let data_base = 8 + 2 + total_entries * 12 + 4;

        for &(tag_id, val) in ascii_tags {
            let mut bytes = val.as_bytes().to_vec();
            bytes.push(0);
            tiff.extend_from_slice(&tag_id.to_le_bytes());
            tiff.extend_from_slice(&2u16.to_le_bytes()); // ASCII
            tiff.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            if bytes.len() <= 4 {
                let mut inline = [0u8; 4];
                inline[..bytes.len()].copy_from_slice(&bytes);
                tiff.extend_from_slice(&inline);
            } else {
                let off = (data_base + data_area.len()) as u32;
                tiff.extend_from_slice(&off.to_le_bytes());
                data_area.extend_from_slice(&bytes);
            }
        }
        for &(tag_id, val) in short_tags {
            tiff.extend_from_slice(&tag_id.to_le_bytes());
            tiff.extend_from_slice(&3u16.to_le_bytes()); // SHORT
            tiff.extend_from_slice(&1u32.to_le_bytes());
            let mut inline = [0u8; 4];
            inline[0..2].copy_from_slice(&val.to_le_bytes());
            tiff.extend_from_slice(&inline);
        }

        tiff.extend_from_slice(&0u32.to_le_bytes()); // Next IFD = 0
        tiff.extend_from_slice(&data_area);
        tiff
    }

    fn make_natural_like_rgba_buffer(w: u32, h: u32) -> RgbaImageBuffer {
        let mut pixels = vec![0u8; (w * h * 4) as usize];
        let mut seed = 0x51A7_9C3Du32;
        for y in 0..h as usize {
            for x in 0..w as usize {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let nr = ((seed >> 24) & 0x0F) as u8;
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let ng = ((seed >> 24) & 0x0F) as u8;
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let nb = ((seed >> 24) & 0x0F) as u8;
                let off = (y * w as usize + x) * 4;
                pixels[off] = ((80 + (x * 90 / w as usize)) as u8).saturating_add(nr);
                pixels[off + 1] = ((75 + (y * 90 / h as usize)) as u8).saturating_add(ng);
                pixels[off + 2] = ((95 + ((x + y) * 50 / (w + h) as usize)) as u8).saturating_add(nb);
                pixels[off + 3] = 255;
            }
        }
        RgbaImageBuffer::from_raw(w, h, pixels).unwrap()
    }

    #[test]
    fn jpeg_app1_xmp_and_app11_jumbf_c2pa_confirms_ai() {
        let mut app1_xmp = b"http://ns.adobe.com/xap/1.0/\0".to_vec();
        app1_xmp.extend_from_slice(
            br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF><rdf:Description iptcExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia" xmp:CreatorTool="OpenAI GPT-4o"/></rdf:RDF></x:xmpmeta>"#,
        );
        let app11_jumbf = b"JP\x00\x01\x00\x00\x00\x01\x00\x00\x00\x40jumbc2pa.manifest\x00OpenAI\x00trainedAlgorithmicMedia";

        let jpeg = make_jpeg_with_segments(&[(0xE1, &app1_xmp), (0xEB, app11_jumbf)]);
        let buf = make_natural_like_rgba_buffer(256, 256);

        let report = detect_ai_generic_image(ImageSourceFormat::Jpeg, &jpeg, &buf);
        assert_eq!(report.source_format, ImageSourceFormat::Jpeg);
        assert_eq!(report.verdict, AiVerdict::ConfirmedAi);
        assert!(report.has_hard_evidence);
        assert!(report.confidence >= 96.0);
        let c2pa = report.c2pa.as_ref().expect("c2pa should be populated");
        assert!(!c2pa.has_cabx_chunk);
        assert!(c2pa.has_xmp_c2pa);
        assert_eq!(
            c2pa.digital_source_type.as_deref(),
            Some("trainedAlgorithmicMedia")
        );
        assert!(c2pa
            .claim_generator
            .as_deref()
            .is_some_and(|g| g.contains("OpenAI")));
        assert!(report
            .evidence
            .iter()
            .any(|e| e.kind == AiEvidenceKind::C2paCredential && e.detail_en.contains("JPEG APP11 JUMBF")));
        assert!(format_ai_report_summary(&report, false).contains("Source Format: JPEG"));
        assert!(format_ai_report_summary(&report, true).contains("图像格式：JPEG"));
        assert_no_exclamation_in_report(&report);

        // Verify all 3 visual overlays work identically on JPEG reports
        let heat = render_ai_visual_overlay(&buf, &report, AiCanvasVisualMode::PatchHeatmap);
        let noise = render_ai_visual_overlay(&buf, &report, AiCanvasVisualMode::NoiseResidual);
        let fft = render_ai_visual_overlay(&buf, &report, AiCanvasVisualMode::FftSpectrum);
        assert_eq!((heat.width, heat.height), (256, 256));
        assert_eq!((noise.width, noise.height), (256, 256));
        assert_eq!((fft.width, fft.height), (512, 512));
    }

    #[test]
    fn jpeg_com_national_standard_aigc_confirms_ai() {
        let aigc_com =
            r#"AIGC{"Label":"1","ContentProducer":"即梦 Dreamina","ProduceID":"JM-2026-998811"}"#
                .as_bytes();
        let jpeg = make_jpeg_with_segments(&[(0xFE, aigc_com)]);
        let buf = make_natural_like_rgba_buffer(192, 192);

        let report = detect_ai_generic_image(ImageSourceFormat::Jpeg, &jpeg, &buf);
        assert_eq!(report.source_format, ImageSourceFormat::Jpeg);
        assert_eq!(report.verdict, AiVerdict::ConfirmedAi);
        assert!(report.has_hard_evidence);
        let aigc = report
            .national_aigc
            .as_ref()
            .expect("national_aigc should be populated from JPEG COM");
        assert_eq!(aigc.label.as_deref(), Some("1"));
        assert_eq!(aigc.content_producer.as_deref(), Some("即梦 Dreamina"));
        assert_eq!(aigc.produce_id.as_deref(), Some("JM-2026-998811"));
        assert!(report.detected_tools.iter().any(|t| t.contains("即梦")));
        assert_no_exclamation_in_report(&report);
    }

    #[test]
    fn jpeg_camera_exif_provides_counter_evidence() {
        let tiff = make_minimal_tiff_exif_le(
            &[(0x010F, "Canon"), (0x0110, "Canon EOS R5")],
            &[(0x8827, 400)], // ISO 400
        );
        let mut app1_exif = b"Exif\0\0".to_vec();
        app1_exif.extend_from_slice(&tiff);

        let jpeg = make_jpeg_with_segments(&[(0xE1, &app1_exif)]);
        let buf = make_natural_like_rgba_buffer(256, 256);

        let report = detect_ai_generic_image(ImageSourceFormat::Jpeg, &jpeg, &buf);
        assert_eq!(report.source_format, ImageSourceFormat::Jpeg);
        assert!(!report.has_hard_evidence);
        assert_eq!(report.verdict, AiVerdict::LikelyOrganic);
        let cam_item = report
            .evidence
            .iter()
            .find(|e| e.kind == AiEvidenceKind::CameraExif)
            .expect("CameraExif counter-evidence should be detected");
        assert_eq!(cam_item.strength, AiEvidenceStrength::CounterEvidence);
        assert!(cam_item.score_delta < 0.0);
        assert!(cam_item.detail_en.contains("Canon"));
        assert!(cam_item.detail_en.contains("EOS R5"));
        assert_no_exclamation_in_report(&report);
    }

    #[test]
    fn webp_riff_xmp_c2pa_and_gif_comment_confirm_ai() {
        let xmp = br#"<x:xmpmeta><rdf:RDF><rdf:Description digitalSourceType="compositeWithTrainedAlgorithmicMedia" claim_generator="Adobe Firefly"/></rdf:RDF></x:xmpmeta>"#;
        let webp = make_webp_with_chunks(&[( *b"VP8 ", &[0u8; 12]), (*b"XMP ", xmp)]);
        let buf = make_natural_like_rgba_buffer(192, 192);

        let report = detect_ai_generic_image(ImageSourceFormat::Webp, &webp, &buf);
        assert_eq!(report.source_format, ImageSourceFormat::Webp);
        assert_eq!(report.verdict, AiVerdict::ConfirmedAi);
        assert!(report.has_hard_evidence);
        let c2pa = report.c2pa.as_ref().expect("WebP XMP C2PA should be detected");
        assert_eq!(
            c2pa.digital_source_type.as_deref(),
            Some("compositeWithTrainedAlgorithmicMedia")
        );
        assert_eq!(c2pa.claim_generator.as_deref(), Some("Adobe Firefly"));
        assert!(format_ai_report_summary(&report, false).contains("Source Format: WebP"));
        assert_no_exclamation_in_report(&report);

        // GIF Comment Extension with National Standard AIGC JSON
        let comment = br#"{"AIGC":{"Label":"1","ContentProducer":"Kling","ProduceID":"KL-01"}}"#;
        let mut gif = Vec::new();
        gif.extend_from_slice(b"GIF89a");
        gif.extend_from_slice(&[0x40, 0x00, 0x40, 0x00, 0x00, 0x00, 0x00]); // 64x64, no GCT
        gif.extend_from_slice(&[0x21, 0xFE]); // Comment Extension
        gif.push(comment.len() as u8);
        gif.extend_from_slice(comment);
        gif.push(0x00); // Block terminator
        gif.push(0x3B); // Trailer

        let gif_report = detect_ai_generic_image(ImageSourceFormat::Gif, &gif, &buf);
        assert_eq!(gif_report.source_format, ImageSourceFormat::Gif);
        assert_eq!(gif_report.verdict, AiVerdict::ConfirmedAi);
        assert!(gif_report.national_aigc.is_some());
        assert_no_exclamation_in_report(&gif_report);
    }

    #[test]
    fn fuse_neural_result_scoring_idempotency_and_hard_evidence_preservation() {
        let buf = make_natural_like_rgba_buffer(256, 256);
        let mut report = detect_ai_generic_image(ImageSourceFormat::Jpeg, &[], &buf);
        assert!(!report.has_hard_evidence);
        assert!(report.neural_result.is_none());

        // 1. High AI probability -> LikelyAi (85% neural weight + ±15% gentle calibration)
        let model_a_ai = NeuralModelResult {
            model_id: "distilled_int8".to_string(),
            model_name: "ai-image-detect-distilled (INT8)".to_string(),
            ai_probability: 0.92,
            real_probability: 0.08,
            tta_crops: 3,
            inference_ms: 42,
        };
        fuse_neural_result(&mut report, model_a_ai.clone());
        assert_eq!(report.verdict, AiVerdict::LikelyAi);
        assert!(report.confidence >= 75.0 && report.confidence <= 100.0);
        assert_eq!(report.neural_result, Some(model_a_ai.clone()));
        assert_eq!(report.evidence[0].kind, AiEvidenceKind::NeuralModel);
        assert_eq!(report.evidence[0].strength, AiEvidenceStrength::Strong);
        assert!(report.evidence[0].detail_en.contains("92.0%"));
        assert!(report.evidence[0].detail_en.contains("42ms"));
        let summary_en = format_ai_report_summary(&report, false);
        assert!(summary_en.contains("Neural Model: ai-image-detect-distilled (INT8)"));
        assert!(summary_en.contains("Source Format: JPEG"));
        assert_no_exclamation_in_report(&report);

        let first_conf = report.confidence;

        // 2. Switch to a different model predicting real (0.08) -> LikelyOrganic, idempotent replacement
        let model_b_real = NeuralModelResult {
            model_id: "smogy_int8".to_string(),
            model_name: "SMOGY Swin AI Detector (INT8)".to_string(),
            ai_probability: 0.08,
            real_probability: 0.92,
            tta_crops: 2,
            inference_ms: 85,
        };
        fuse_neural_result(&mut report, model_b_real.clone());
        assert_eq!(report.verdict, AiVerdict::LikelyOrganic);
        assert!(report.confidence < 45.0);
        assert_eq!(
            report
                .evidence
                .iter()
                .filter(|e| e.kind == AiEvidenceKind::NeuralModel)
                .count(),
            1,
            "Prior NeuralModel evidence item must be replaced idempotently"
        );
        assert_eq!(report.neural_result, Some(model_b_real));
        assert_no_exclamation_in_report(&report);

        // 3. Switch back to model_a_ai -> exact same fused confidence as first run (full idempotency)
        fuse_neural_result(&mut report, model_a_ai);
        assert!((report.confidence - first_conf).abs() < 1e-4);
        assert_eq!(report.verdict, AiVerdict::LikelyAi);

        // 4. Hard-evidence report stays ConfirmedAi (96..=100) even if neural model says Real
        let doc = generate_sample_png("ai_artwork").unwrap();
        let mut hard_report = detect_ai_image(&doc, None);
        assert_eq!(hard_report.verdict, AiVerdict::ConfirmedAi);
        assert!(hard_report.has_hard_evidence);
        let orig_hard_conf = hard_report.confidence;

        fuse_neural_result(
            &mut hard_report,
            NeuralModelResult {
                model_id: "custom".to_string(),
                model_name: "Custom Model! Check".to_string(),
                ai_probability: 0.05,
                real_probability: 0.95,
                tta_crops: 1,
                inference_ms: 19,
            },
        );
        assert_eq!(hard_report.verdict, AiVerdict::ConfirmedAi);
        assert!((hard_report.confidence - orig_hard_conf).abs() < 1e-4);
        assert!(hard_report.confidence >= 96.0 && hard_report.confidence <= 100.0);
        assert!(hard_report.neural_result.is_some());
        assert_eq!(hard_report.evidence[0].kind, AiEvidenceKind::NeuralModel);
        assert_no_exclamation_in_report(&hard_report);

        // 5. Serde backward compatibility: legacy report JSON without new fields deserializes cleanly
        let mut val = serde_json::to_value(&hard_report).unwrap();
        let obj = val.as_object_mut().unwrap();
        obj.remove("neural_result");
        obj.remove("source_format");
        let legacy: AiDetectionReport = serde_json::from_value(val).unwrap();
        assert_eq!(legacy.source_format, ImageSourceFormat::Png);
        assert!(legacy.neural_result.is_none());
    }

    fn assert_no_exclamation_in_ensemble(report: &NeuralEnsembleReport) {
        let check = |s: &str, field: &str| {
            assert!(
                !s.contains('!') && !s.contains('！'),
                "Unexpected exclamation mark in {field}: {s}"
            );
        };
        check(report.recommendation.label_zh(), "recommendation.label_zh");
        check(report.recommendation.label_en(), "recommendation.label_en");
        check(&report.title_zh, "title_zh");
        check(&report.title_en, "title_en");
        check(&report.reason_zh, "reason_zh");
        check(&report.reason_en, "reason_en");
        if let Some(ref d) = report.disagreement_note_zh {
            check(d, "disagreement_note_zh");
        }
        if let Some(ref d) = report.disagreement_note_en {
            check(d, "disagreement_note_en");
        }
        for e in &report.model_entries {
            check(&e.model_name, "entry.model_name");
            check(&e.specialty_zh, "entry.specialty_zh");
            check(&e.specialty_en, "entry.specialty_en");
            check(&e.verdict_zh, "entry.verdict_zh");
            check(&e.verdict_en, "entry.verdict_en");
        }
    }

    #[test]
    fn neural_ensemble_covers_all_five_recommendation_scenarios() {
        // Scenario 1A (Exact user FLUX.2 face-swap case):
        // SMOGY = 0% + Deepfake v2 = 73% global / 91% face crop / 4% background
        let smogy_fs = build_per_model_ensemble_entry(
            "smogy_int8",
            "SMOGY Swin AI Detector",
            ModelSpecialty::LegacyDiffusion,
            0.00,
            Some(0.02),
            0.03,
            0.00,
            None,
            None,
            6,
            120,
        );
        let deepfake_fs = build_per_model_ensemble_entry(
            "deepfake_v2_int8",
            "Deepfake v2 Face Specialist",
            ModelSpecialty::FaceDeepfake,
            0.73,
            Some(0.91),
            0.91,
            0.04,
            None,
            None,
            6,
            140,
        );
        let face_region = DetectedFaceRegion {
            x: 80,
            y: 40,
            width: 96,
            height: 96,
            detect_score: 0.97,
            best_fake_prob: 0.91,
            mean_fake_prob: 0.465,
            top_model_name: "Deepfake v2 Face Specialist".to_string(),
        };
        let rep_fs = summarize_neural_ensemble(
            vec![smogy_fs, deepfake_fs],
            vec![face_region],
            vec![
                NeuralTileScore {
                    x: 0,
                    y: 0,
                    width: 128,
                    height: 128,
                    is_face_region: false,
                    fake_prob: 0.04,
                    top_model_name: "Deepfake v2 Face Specialist".to_string(),
                },
                NeuralTileScore {
                    x: 64,
                    y: 32,
                    width: 128,
                    height: 128,
                    is_face_region: true,
                    fake_prob: 0.91,
                    top_model_name: "Deepfake v2 Face Specialist".to_string(),
                },
            ],
            true,
        );
        assert_eq!(
            rep_fs.recommendation,
            EnsembleRecommendationKind::LocalFaceSwapOrInpaint
        );
        assert!(
            rep_fs.effective_ai_probability >= 0.80,
            "local face-swap must not be diluted to ~36%: {}",
            rep_fs.effective_ai_probability
        );
        assert!(rep_fs.local_vs_bg_delta >= 0.70);
        assert!(rep_fs.reason_zh.contains("SMOGY"));
        assert!(rep_fs.disagreement_note_zh.is_some());
        assert_no_exclamation_in_ensemble(&rep_fs);

        // Scenario 1B: 3-class model Deepfake >= 55% on face crop with real background
        let three_class_fs = build_per_model_ensemble_entry(
            "ai_deepfake_real_3class",
            "AI / Deepfake / Real 3-Class",
            ModelSpecialty::ThreeClassSynthetic,
            0.36,
            Some(0.83),
            0.83,
            0.06,
            Some(ThreeClassProbs {
                artificial: 0.08,
                deepfake: 0.28,
                real: 0.64,
            }),
            Some(ThreeClassProbs {
                artificial: 0.05,
                deepfake: 0.78,
                real: 0.17,
            }),
            5,
            150,
        );
        let rep_3c = summarize_neural_ensemble(
            vec![three_class_fs],
            vec![DetectedFaceRegion {
                x: 60,
                y: 30,
                width: 80,
                height: 80,
                detect_score: 0.95,
                best_fake_prob: 0.83,
                mean_fake_prob: 0.83,
                top_model_name: "AI / Deepfake / Real 3-Class".to_string(),
            }],
            vec![],
            true,
        );
        assert_eq!(
            rep_3c.recommendation,
            EnsembleRecommendationKind::LocalFaceSwapOrInpaint
        );
        assert!(rep_3c.reason_zh.contains("Deepfake"));
        assert_no_exclamation_in_ensemble(&rep_3c);

        // Scenario 1C: Non-face local AI inpainting hotspot (>= 0.75 vs <= 0.35 bg)
        let frontier_inpaint = build_per_model_ensemble_entry(
            "frontier_2026_fp16",
            "Frontier 2026 FLUX.2",
            ModelSpecialty::FrontierModernAi,
            0.35,
            None,
            0.88,
            0.06,
            None,
            None,
            6,
            210,
        );
        let rep_inpaint = summarize_neural_ensemble(
            vec![frontier_inpaint],
            vec![],
            vec![
                NeuralTileScore {
                    x: 0,
                    y: 0,
                    width: 128,
                    height: 128,
                    is_face_region: false,
                    fake_prob: 0.06,
                    top_model_name: "Frontier 2026 FLUX.2".to_string(),
                },
                NeuralTileScore {
                    x: 128,
                    y: 128,
                    width: 128,
                    height: 128,
                    is_face_region: false,
                    fake_prob: 0.88,
                    top_model_name: "Frontier 2026 FLUX.2".to_string(),
                },
            ],
            true,
        );
        assert_eq!(
            rep_inpaint.recommendation,
            EnsembleRecommendationKind::LocalFaceSwapOrInpaint
        );
        assert!(rep_inpaint.effective_ai_probability >= 0.80);
        assert_no_exclamation_in_ensemble(&rep_inpaint);

        // Scenario 2: Full-image FLUX.2 where Frontier2026 = 99% and SMOGY = 1%
        let frontier_full = build_per_model_ensemble_entry(
            "frontier_2026_fp16",
            "Frontier 2026 FLUX.2",
            ModelSpecialty::FrontierModernAi,
            0.99,
            None,
            0.98,
            0.92,
            None,
            None,
            5,
            260,
        );
        let smogy_full = build_per_model_ensemble_entry(
            "smogy_int8",
            "SMOGY Swin AI Detector",
            ModelSpecialty::LegacyDiffusion,
            0.01,
            None,
            0.02,
            0.01,
            None,
            None,
            5,
            110,
        );
        let rep_full = summarize_neural_ensemble(vec![frontier_full, smogy_full], vec![], vec![], true);
        assert_eq!(
            rep_full.recommendation,
            EnsembleRecommendationKind::FullImageAiGenerated
        );
        assert!(rep_full.effective_ai_probability >= 0.85);
        assert!(rep_full.disagreement_note_zh.is_some());
        assert_no_exclamation_in_ensemble(&rep_full);

        // Scenario 3: SMOGY = 0% + Deepfake v2 = 73% with NO face detected -> ModelDisagreementReview
        let smogy_dis = build_per_model_ensemble_entry(
            "smogy_int8",
            "SMOGY Swin AI Detector",
            ModelSpecialty::LegacyDiffusion,
            0.00,
            None,
            0.02,
            0.00,
            None,
            None,
            5,
            105,
        );
        let deepfake_dis = build_per_model_ensemble_entry(
            "deepfake_v2_int8",
            "Deepfake v2 Face Specialist",
            ModelSpecialty::FaceDeepfake,
            0.73,
            None,
            0.73,
            0.55,
            None,
            None,
            5,
            130,
        );
        let rep_dis = summarize_neural_ensemble(vec![smogy_dis, deepfake_dis], vec![], vec![], false);
        assert_eq!(
            rep_dis.recommendation,
            EnsembleRecommendationKind::ModelDisagreementReview
        );
        assert!(
            rep_dis.effective_ai_probability >= 0.55,
            "must NOT average 0% and 73% down to 36% real: {}",
            rep_dis.effective_ai_probability
        );
        assert!(rep_dis.max_model_spread >= 0.70);
        assert!(rep_dis.disagreement_note_zh.is_some());
        assert_no_exclamation_in_ensemble(&rep_dis);

        // Scenario 4: SuspiciousSynthetic (borderline moderate consensus ~56%)
        let mod_a = build_per_model_ensemble_entry(
            "commfor",
            "Community Forensics ViT",
            ModelSpecialty::CrossGeneratorForensics,
            0.56,
            None,
            0.58,
            0.50,
            None,
            None,
            4,
            180,
        );
        let mod_b = build_per_model_ensemble_entry(
            "distilled",
            "Distilled Lightweight",
            ModelSpecialty::GeneralLightweight,
            0.54,
            None,
            0.55,
            0.48,
            None,
            None,
            4,
            80,
        );
        let rep_sus = summarize_neural_ensemble(vec![mod_a, mod_b], vec![], vec![], true);
        assert_eq!(
            rep_sus.recommendation,
            EnsembleRecommendationKind::SuspiciousSynthetic
        );
        assert!((0.45..0.70).contains(&rep_sus.effective_ai_probability));
        assert_no_exclamation_in_ensemble(&rep_sus);

        // Scenario 5: ConsistentAuthentic (all models < 10%)
        let auth_a = build_per_model_ensemble_entry(
            "frontier_2026_fp16",
            "Frontier 2026 FLUX.2",
            ModelSpecialty::FrontierModernAi,
            0.03,
            Some(0.05),
            0.06,
            0.03,
            None,
            None,
            5,
            200,
        );
        let auth_b = build_per_model_ensemble_entry(
            "deepfake_v2_int8",
            "Deepfake v2 Face Specialist",
            ModelSpecialty::FaceDeepfake,
            0.06,
            Some(0.08),
            0.08,
            0.04,
            None,
            None,
            5,
            130,
        );
        let auth_c = build_per_model_ensemble_entry(
            "smogy_int8",
            "SMOGY Swin AI Detector",
            ModelSpecialty::LegacyDiffusion,
            0.01,
            Some(0.02),
            0.02,
            0.01,
            None,
            None,
            5,
            100,
        );
        let rep_auth = summarize_neural_ensemble(vec![auth_a, auth_b, auth_c], vec![], vec![], true);
        assert_eq!(
            rep_auth.recommendation,
            EnsembleRecommendationKind::ConsistentAuthentic
        );
        assert!(rep_auth.effective_ai_probability < 0.10);
        assert!(rep_auth.recommended_confidence >= 85.0);
        assert!(rep_auth.disagreement_note_zh.is_none());
        assert_no_exclamation_in_ensemble(&rep_auth);
    }

    #[test]
    fn neural_ensemble_flat_legacy_outlier_cannot_manufacture_phantom_local_delta() {
        // Reproduces the exact 6-model live profile on real human portrait `portrait_face.jpg`:
        // - Frontier2026: global 1%, face 0%, local 0%, bg 0% (delta 0%)
        // - CVPR25:       global 0%, face 0%, local 0%, bg 0% (delta 0%)
        // - DeepfakeV2:   global 57%, face 67%, local 67%, bg 60% (delta +7%)
        // - 3-Class:      global 69%, face 60%, local 75%, bg 68% (delta +7%)
        // - Distilled:    global 47%, face 49%, local 53%, bg 42% (delta +11%)
        // - SMOGY (LegacyDiffusion): flat 100% everywhere (delta 0%)
        let frontier = build_per_model_ensemble_entry(
            "frontier_2026_fp16",
            "Frontier 2026 FLUX.2 (FP16)",
            ModelSpecialty::FrontierModernAi,
            0.01,
            Some(0.00),
            0.00,
            0.00,
            None,
            None,
            7,
            1580,
        );
        let cvpr25 = build_per_model_ensemble_entry(
            "community_forensics_vit",
            "CommunityForensics CVPR25 (FP32)",
            ModelSpecialty::CrossGeneratorForensics,
            0.00,
            Some(0.00),
            0.00,
            0.00,
            None,
            None,
            7,
            1160,
        );
        let deepfake = build_per_model_ensemble_entry(
            "deepfake_v2_int8",
            "Deepfake Detector v2 (INT8)",
            ModelSpecialty::FaceDeepfake,
            0.57,
            Some(0.67),
            0.67,
            0.60,
            None,
            None,
            7,
            665,
        );
        let three_class = build_per_model_ensemble_entry(
            "ai_deepfake_real_3class",
            "AI / Deepfake / Real 3-Class (INT8)",
            ModelSpecialty::ThreeClassSynthetic,
            0.69,
            Some(0.60),
            0.75,
            0.68,
            Some(ThreeClassProbs {
                artificial: 0.37,
                deepfake: 0.32,
                real: 0.31,
            }),
            Some(ThreeClassProbs {
                artificial: 0.27,
                deepfake: 0.32,
                real: 0.40,
            }),
            7,
            680,
        );
        let distilled = build_per_model_ensemble_entry(
            "distilled_int8",
            "AI Image Detect Distilled (INT8)",
            ModelSpecialty::GeneralLightweight,
            0.47,
            Some(0.49),
            0.53,
            0.42,
            None,
            None,
            7,
            228,
        );
        let smogy = build_per_model_ensemble_entry(
            "smogy_int8",
            "SMOGY AI Detector (INT8)",
            ModelSpecialty::LegacyDiffusion,
            1.00,
            Some(1.00),
            1.00,
            1.00,
            None,
            None,
            7,
            3050,
        );

        let report = summarize_neural_ensemble(
            vec![frontier, cvpr25, deepfake, three_class, distilled, smogy],
            vec![DetectedFaceRegion {
                x: 227,
                y: 93,
                width: 30,
                height: 39,
                detect_score: 0.91,
                best_fake_prob: 0.67,
                mean_fake_prob: 0.42,
                top_model_name: "Deepfake Detector v2 (INT8)".to_string(),
            }],
            vec![NeuralTileScore {
                x: 0,
                y: 0,
                width: 274,
                height: 171,
                is_face_region: true,
                fake_prob: 0.51,
                top_model_name: "AI / Deepfake / Real 3-Class (INT8)".to_string(),
            }],
            true,
        );

        assert!(
            report.local_vs_bg_delta <= 0.12,
            "flat-100% LegacyDiffusion outlier must NOT manufacture a phantom +62% local delta, got {}",
            report.local_vs_bg_delta
        );
        assert!(
            report.local_peak_prob <= 0.76,
            "local_peak_prob must reflect non-legacy entries (<= 0.76), not flat-100% SMOGY, got {}",
            report.local_peak_prob
        );
        assert!(
            (report.local_peak_prob - 0.75).abs() < 1e-4,
            "expected local_peak_prob == 0.75 from 3-Class, got {}",
            report.local_peak_prob
        );
        assert_ne!(
            report.recommendation,
            EnsembleRecommendationKind::LocalFaceSwapOrInpaint,
            "real human portrait with <= 11% same-model delta must NOT trigger LocalFaceSwapOrInpaint"
        );
        assert_eq!(
            report.recommendation,
            EnsembleRecommendationKind::ModelDisagreementReview
        );
        assert_no_exclamation_in_ensemble(&report);

        // Fallback check: when ONLY LegacyDiffusion models ran, local_peak_prob & delta still work
        let legacy_only = summarize_neural_ensemble(
            vec![build_per_model_ensemble_entry(
                "smogy_int8",
                "SMOGY AI Detector (INT8)",
                ModelSpecialty::LegacyDiffusion,
                0.20,
                Some(0.85),
                0.85,
                0.10,
                None,
                None,
                5,
                150,
            )],
            vec![],
            vec![],
            true,
        );
        assert!((legacy_only.local_peak_prob - 0.85).abs() < 1e-4);
        assert!((legacy_only.local_vs_bg_delta - 0.75).abs() < 1e-4);
    }
}
