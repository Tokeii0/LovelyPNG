use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use gpui::{RenderImage, Window};
use lovely_png_core::ai_detect::{AiCanvasVisualMode, AiDetectionReport};
use lovely_png_core::forensics::{CustomLsbConfig, CustomLsbResult, DeepSearchReport};
use lovely_png_core::similarity::{SimilarityAlignMode, SimilarityReport, SimilarityVerdict};
use lovely_png_core::{
    AuthenticityReport, CandidateSource, ChannelView, ChunkCategory, ChunkId, ChunkType,
    ColorType, CoreError, DEFAULT_ELA_QUALITY, DEFAULT_ELA_SCALE, DecodeOutput, DeepSearchFinding,
    DeepSearchTarget, DetectedFaceRegion, DimensionCandidate, EditSafetyMode, FileContextHint,
    IhdrInfo, ImageSourceFormat, ModelSpecialty, NeuralEnsembleReport, NeuralModelResult,
    NeuralTileScore, PerModelEnsembleEntry, PixelInspectorSample, PngChunk, PngDocument,
    PresetBlockKind, PreviewOptions, RepairActionLog, RgbaImageBuffer, StegoOverlayVisualMode,
    ThreeClassProbs, analyze_authenticity_generic, analyze_authenticity_png,
    apply_dimension_candidate, apply_preset_block_to_doc, build_per_model_ensemble_entry,
    compute_crc, decode_document, diagnose_png_repair, encode_rgba_to_png_bytes,
    fuse_authenticity_ensemble, fuse_authenticity_neural, fuse_neural_result, generate_sample_png,
    list_preset_blocks, list_sample_presets, refresh_authenticity_ela, render_ai_visual_overlay,
    render_block_grid_overlay, render_copy_move_overlay, render_diff_heatmap, render_ela_overlay,
    render_neural_local_overlay, scanline_stride_bytes, summarize_neural_ensemble,
    transfer_chunk_to_doc,
};

use crate::components::thumbnail::rgba_to_render_image;
use crate::components::toast::{ToastLevel, ToastMessage};
use crate::i18n::{Lang, tr};
use crate::onnx_ai::{self, AiModelPreset, DownloadStage};
use crate::theme::{ThemeColors, ThemeMode};
use crate::updater::{
    PersistedSettings, ReleaseInfo, load_persisted_settings, save_persisted_settings,
};

/// Top-level studio mode: beginner-friendly Easy Studio vs. deep Expert Lab.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WorkspaceMode {
    Easy,
    Expert,
}

impl WorkspaceMode {
    pub const fn is_expert(self) -> bool {
        matches!(self, Self::Expert)
    }
}

/// Logical 3-group categorization for the far-left Icon Rail.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ToolRailGroup {
    Structure,
    Image,
    Analysis,
}

/// Active tool panel selected in the V2 far-left Icon Rail.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ToolRailTab {
    Blocks,
    Palette,
    Repair,
    Optimize,
    Privacy,
    Forensics,
    AiDetect,
}

impl ToolRailTab {
    #[allow(dead_code)]
    pub const ALL: &'static [ToolRailTab] = &[
        ToolRailTab::Blocks,
        ToolRailTab::Palette,
        ToolRailTab::Repair,
        ToolRailTab::Optimize,
        ToolRailTab::Privacy,
        ToolRailTab::Forensics,
        ToolRailTab::AiDetect,
    ];

    #[allow(dead_code)]
    pub const STRUCTURE_TABS: &'static [ToolRailTab] = &[ToolRailTab::Blocks, ToolRailTab::Privacy];

    #[allow(dead_code)]
    pub const IMAGE_TABS: &'static [ToolRailTab] = &[ToolRailTab::Palette, ToolRailTab::Optimize];

    #[allow(dead_code)]
    pub const ANALYSIS_TABS: &'static [ToolRailTab] = &[
        ToolRailTab::Forensics,
        ToolRailTab::AiDetect,
        ToolRailTab::Repair,
    ];

    /// Returns the 3-group IA section owning this rail tab.
    #[allow(dead_code)]
    pub const fn group(self) -> ToolRailGroup {
        match self {
            Self::Blocks | Self::Privacy => ToolRailGroup::Structure,
            Self::Palette | Self::Optimize => ToolRailGroup::Image,
            Self::Forensics | Self::AiDetect | Self::Repair => ToolRailGroup::Analysis,
        }
    }

    /// Maps an `ExpertInspectorTab` focus target to its matching V2 Icon Rail panel.
    pub const fn from_expert_inspector_tab(tab: ExpertInspectorTab) -> Self {
        match tab {
            ExpertInspectorTab::Repair => Self::Repair,
            ExpertInspectorTab::Forensics | ExpertInspectorTab::Diagnostics => Self::Forensics,
            ExpertInspectorTab::Structured | ExpertInspectorTab::Hex => Self::Blocks,
        }
    }

    /// Short localized display label for this icon rail tab.
    #[allow(dead_code)]
    pub const fn label_zh(self) -> &'static str {
        match self {
            Self::Blocks => "块管理",
            Self::Privacy => "元数据与隐私",
            Self::Palette => "色彩与调色板",
            Self::Optimize => "优化与动图",
            Self::Forensics => "深度分析",
            Self::AiDetect => "真伪取证",
            Self::Repair => "智能修复",
        }
    }

    /// Short English display label for this icon rail tab.
    #[allow(dead_code)]
    pub const fn label_en(self) -> &'static str {
        match self {
            Self::Blocks => "Chunks",
            Self::Privacy => "Metadata",
            Self::Palette => "Palette",
            Self::Optimize => "Optimize & APNG",
            Self::Forensics => "Deep Analysis",
            Self::AiDetect => "Forensics",
            Self::Repair => "Smart Repair",
        }
    }

    /// Detailed localized hover tooltip for this icon rail tab.
    #[allow(dead_code)]
    pub const fn tooltip_zh(self) -> &'static str {
        match self {
            Self::Blocks => "块管理",
            Self::Privacy => "元数据与隐私",
            Self::Palette => "色彩与调色板",
            Self::Optimize => "优化与动图",
            Self::Forensics => "深度分析",
            Self::AiDetect => "真伪取证 · AI 识别 · 溯源分析",
            Self::Repair => "智能修复",
        }
    }

    /// Detailed English hover tooltip for this icon rail tab.
    #[allow(dead_code)]
    pub const fn tooltip_en(self) -> &'static str {
        match self {
            Self::Blocks => "Chunks",
            Self::Privacy => "Metadata & Privacy",
            Self::Palette => "Color & Palette",
            Self::Optimize => "Optimize & APNG",
            Self::Forensics => "Deep Analysis",
            Self::AiDetect => "Forensics · AI & Provenance",
            Self::Repair => "Smart Repair",
        }
    }
}

/// Sub-tab inside the Authenticity Forensics side drawer (`ToolRailTab::AiDetect`).
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AuthenticitySubTab {
    #[default]
    Overview,
    TamperCanvas,
    Provenance,
    AiModels,
}

#[allow(dead_code)]
impl AuthenticitySubTab {
    pub const ALL: &'static [AuthenticitySubTab] = &[
        AuthenticitySubTab::Overview,
        AuthenticitySubTab::TamperCanvas,
        AuthenticitySubTab::Provenance,
        AuthenticitySubTab::AiModels,
    ];

    pub const fn label_zh(self) -> &'static str {
        match self {
            Self::Overview => "总览与矛盾",
            Self::TamperCanvas => "篡改画布",
            Self::Provenance => "溯源链路",
            Self::AiModels => "AI 与模型",
        }
    }

    pub const fn label_en(self) -> &'static str {
        match self {
            Self::Overview => "Overview",
            Self::TamperCanvas => "Tamper Canvas",
            Self::Provenance => "Provenance",
            Self::AiModels => "AI & Models",
        }
    }
}

/// Active tab inside the full-width Authenticity Forensics Workbench modal.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AuthenticityModalTab {
    #[default]
    ChainAndTimeline,
    ContradictionsAndTamper,
    MetadataAndC2pa,
    Explanation,
    Selection,
    RegionImpact,
    Consensus,
    Stability,
    Batch,
    Calibration,
}

#[allow(dead_code)]
impl AuthenticityModalTab {
    pub const ALL: &'static [AuthenticityModalTab] = &[
        AuthenticityModalTab::ChainAndTimeline,
        AuthenticityModalTab::ContradictionsAndTamper,
        AuthenticityModalTab::MetadataAndC2pa,
        AuthenticityModalTab::Explanation,
        AuthenticityModalTab::Selection,
        AuthenticityModalTab::RegionImpact,
        AuthenticityModalTab::Consensus,
        AuthenticityModalTab::Stability,
        AuthenticityModalTab::Batch,
        AuthenticityModalTab::Calibration,
    ];

    pub fn is_ai_tool(self) -> bool {
        !matches!(
            self,
            Self::ChainAndTimeline | Self::ContradictionsAndTamper | Self::MetadataAndC2pa
        )
    }

    pub const fn label_zh(self) -> &'static str {
        match self {
            Self::ChainAndTimeline => "溯源链与时间线",
            Self::ContradictionsAndTamper => "矛盾与局部篡改",
            Self::MetadataAndC2pa => "元数据与 C2PA 凭证",
            Self::Explanation => "判定依据",
            Self::Selection => "框选与截图",
            Self::RegionImpact => "分数影响图",
            Self::Consensus => "共识与重绘",
            Self::Stability => "稳定性",
            Self::Batch => "批量与关系",
            Self::Calibration => "反馈与校准",
        }
    }

    pub const fn label_en(self) -> &'static str {
        match self {
            Self::ChainAndTimeline => "Chain & Timeline",
            Self::ContradictionsAndTamper => "Contradictions & Tamper",
            Self::MetadataAndC2pa => "Metadata & C2PA",
            Self::Explanation => "Evidence",
            Self::Selection => "Select & crop",
            Self::RegionImpact => "Score map",
            Self::Consensus => "Local votes",
            Self::Stability => "Stability",
            Self::Batch => "Batch & links",
            Self::Calibration => "Calibration",
        }
    }
}

/// Visual forensic overlay rendered on the main canvas for local tamper and AI inspection.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ForensicCanvasOverlay {
    #[default]
    None,
    NeuralLocal,
    Ela,
    BlockGrid,
    CopyMove,
    PatchHeatmap,
    NoiseResidual,
    FftSpectrum,
}

#[allow(dead_code)]
impl ForensicCanvasOverlay {
    pub const ACTIVE_MODES: &'static [ForensicCanvasOverlay] = &[
        ForensicCanvasOverlay::NeuralLocal,
        ForensicCanvasOverlay::Ela,
        ForensicCanvasOverlay::BlockGrid,
        ForensicCanvasOverlay::CopyMove,
        ForensicCanvasOverlay::PatchHeatmap,
        ForensicCanvasOverlay::NoiseResidual,
        ForensicCanvasOverlay::FftSpectrum,
    ];

    pub const fn is_active(self) -> bool {
        !matches!(self, Self::None)
    }

    pub const fn to_ai_visual_mode(self) -> Option<AiCanvasVisualMode> {
        match self {
            Self::PatchHeatmap => Some(AiCanvasVisualMode::PatchHeatmap),
            Self::NoiseResidual => Some(AiCanvasVisualMode::NoiseResidual),
            Self::FftSpectrum => Some(AiCanvasVisualMode::FftSpectrum),
            Self::None | Self::NeuralLocal | Self::Ela | Self::BlockGrid | Self::CopyMove => None,
        }
    }

    pub const fn from_ai_visual_mode(mode: AiCanvasVisualMode) -> Self {
        match mode {
            AiCanvasVisualMode::PatchHeatmap => Self::PatchHeatmap,
            AiCanvasVisualMode::NoiseResidual => Self::NoiseResidual,
            AiCanvasVisualMode::FftSpectrum => Self::FftSpectrum,
        }
    }

    pub const fn label_zh(self) -> &'static str {
        match self {
            Self::None => "原图",
            Self::NeuralLocal => "神经人脸/局部热图",
            Self::Ela => "ELA 误差热图",
            Self::BlockGrid => "8×8 网格与幽灵",
            Self::CopyMove => "复制移动克隆",
            Self::PatchHeatmap => "局部异常热力图",
            Self::NoiseResidual => "高频噪声残差",
            Self::FftSpectrum => "2D 频谱图",
        }
    }

    pub const fn label_en(self) -> &'static str {
        match self {
            Self::None => "Original",
            Self::NeuralLocal => "Neural Face/Local Map",
            Self::Ela => "ELA Error Map",
            Self::BlockGrid => "8x8 Grid & Ghost",
            Self::CopyMove => "Copy-Move Clones",
            Self::PatchHeatmap => "Patch Heatmap",
            Self::NoiseResidual => "Noise Residual",
            Self::FftSpectrum => "2D FFT Spectrum",
        }
    }

    pub const fn guide_zh(self) -> &'static str {
        match self {
            Self::None => "显示原始图像画面，不叠加取证热力图。",
            Self::NeuralLocal => {
                "青绿框表示偏向实拍人脸，琥珀/珊瑚红框与暖色区块标出多模型定位的疑似换脸或局部 AI 重绘区域。"
            }
            Self::Ela => {
                "高亮亮斑表示该区域与周围压缩误差等级不一致，常见于局部拼接、涂改或后贴文字。"
            }
            Self::BlockGrid => {
                "叠加 8×8 JPEG 宏块相位与多质量幽灵差异，偏离常规网格或局部块异常提示二次压缩或裁剪。"
            }
            Self::CopyMove => {
                "高亮配对连线标出画面内部高度相似的复制粘贴纹理块，辅助识别克隆修图痕迹。"
            }
            Self::PatchHeatmap => {
                "暖琥珀至珊瑚红区域表示局部噪声与纹理统计显著偏离整图基线，深蓝灰区域表示分布平稳。"
            }
            Self::NoiseResidual => {
                "青白高亮显示像素级高频细节与颗粒分布，实拍通常颗粒均匀，过度平滑或合成拼接处会呈暗斑。"
            }
            Self::FftSpectrum => {
                "中心为低频亮度、外围为高频纹理，琥珀色圆环标出偏离中心轴的周期性上采样尖峰。"
            }
        }
    }

    pub const fn guide_en(self) -> &'static str {
        match self {
            Self::None => "Displays the original image without a forensic overlay.",
            Self::NeuralLocal => {
                "Teal boxes mark likely real faces; amber/coral boxes and warm tiles highlight suspected face-swap or local AI inpainting regions."
            }
            Self::Ela => {
                "Bright spots reveal regions with different JPEG recompression error levels, indicating local splicing or retouching."
            }
            Self::BlockGrid => {
                "Visualizes 8x8 JPEG macroblock phase alignment and multi-quality Ghost divergence to surface cropping or double compression."
            }
            Self::CopyMove => {
                "Highlights matched source and destination regions copied within the same image."
            }
            Self::PatchHeatmap => {
                "Amber-to-coral regions highlight blocks whose noise and texture statistics deviate from the image baseline."
            }
            Self::NoiseResidual => {
                "Cyan-white highlights high-frequency micro-noise; natural photos show even grain while over-smoothed areas stay dark."
            }
            Self::FftSpectrum => {
                "Center represents low frequencies and edges high frequencies; amber rings mark off-axis periodic upsampler peaks."
            }
        }
    }
}

/// Deferred shell-level actions requested by child views (`ExpertInspectorView`,
/// `AuthenticityModalView`, `CanvasView`) and executed by `LovelyPngApp`.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PendingAppAction {
    ExportAuthenticityHtml,
    ExportAuthenticityJson,
    RunAuthenticityOnnxInference,
    DownloadAuthenticityOnnxModel,
    DownloadAiBackend(onnx_ai::InferenceBackend),
    PickCustomOnnxModel,
    RunMultiModelEnsemble,
    DownloadRecommendedEnsembleBundle,
}

/// Active editor tab inside the Dedicated Chunk Editor Modal.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChunkEditorModalTab {
    Structured,
    Hex,
}

/// State for the Dedicated Chunk Editor Modal (`Structured` / `Hex` editing for one chunk).
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkEditorModalState {
    pub chunk_id: ChunkId,
    pub tab: ChunkEditorModalTab,
    pub hex_page_offset: usize,
    pub hex_search_query: String,
}

/// Interactive before/after comparison mode on the main image canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompareMode {
    /// Draggable vertical wipe divider (Before on left, After on right).
    Split,
    /// Side-by-side synchronized Before and After frames.
    SideBySide,
    /// Amplified pixel-difference heatmap highlighting changed regions.
    DiffHeatmap,
    /// Full canvas showing the current modified document.
    SingleModified,
    /// Shows the unmodified original while holding Space or toggle.
    HoldOriginal,
}

/// Visual inspection overlay applied to the live image canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CanvasOverlayMode {
    Normal,
    Channel(ChannelView),
    FilterHeatmap,
    BitPlane { channel: u8, bit: u8 },
    LsbHighlight,
    /// Amplified near-dominant / semi-transparent pixel highlighter (`forensics::render_subtle_diff_overlay`).
    SubtleDiff,
    /// 2D scatter plot of APNG `fcTL (x_offset, y_offset)` coordinates (`apng::render_apng_offset_plot`).
    ApngOffsetPlot,
    /// Offline AI forensics visual overlay (`ai_detect::render_ai_visual_overlay`).
    AiVisual(AiCanvasVisualMode),
}

/// Semantic visual tone for live drag-and-drop insertion, deletion, or preset injection previews.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DragInsertionTone {
    Valid,
    Snapped,
    Violation,
    Delete,
    Inject,
}

/// Ephemeral live preview state computed while dragging a PNG chunk or preset block over a drop slot.
#[derive(Debug, Clone, PartialEq)]
pub struct LiveDragPreview {
    pub label_zh: String,
    pub label_en: String,
    pub tone: DragInsertionTone,
    pub preview_doc: PngDocument,
    /// Additional chunks temporarily muted during this live drag preview
    /// (merged with `DocumentTab::muted_chunk_ids` when decoding).
    pub extra_disabled: Vec<ChunkId>,
    /// Deduplication key identifying the dragged source item.
    pub source_key: u64,
    /// Deduplication key identifying the hovered drop slot to avoid redundant re-decodes.
    pub slot_key: u64,
}

/// Ephemeral hover-preview effect triggered when hovering Easy/Expert cards, swatches, or drag targets.
#[derive(Debug, Clone, PartialEq)]
pub enum HoverPreviewEffect {
    None,
    OverrideGamma(f32),
    OverrideBkgd([u8; 3]),
    DisableTrns,
    HighlightPalette(u8),
    HighlightTransparent,
    TempOverlay(CanvasOverlayMode),
    TempDocument(PngDocument),
    DragSimulation(Box<LiveDragPreview>),
}

impl HoverPreviewEffect {
    pub const fn is_active(&self) -> bool {
        !matches!(self, Self::None)
    }

    /// Computes effective `PreviewOptions` when this hover preview is active.
    pub fn apply_to_preview_options(&self, base: &PreviewOptions) -> PreviewOptions {
        let mut opts = base.clone();
        match self {
            Self::None | Self::TempOverlay(_) | Self::TempDocument(_) => {}
            Self::DragSimulation(sim) => {
                for &id in &sim.extra_disabled {
                    if !opts.disabled_chunk_ids.contains(&id) {
                        opts.disabled_chunk_ids.push(id);
                    }
                }
            }
            Self::OverrideGamma(g) => {
                opts.apply_gamma = true;
                opts.override_gamma = Some(*g);
            }
            Self::OverrideBkgd(rgb) => {
                opts.apply_bkgd = true;
                opts.override_bkgd = Some(*rgb);
            }
            Self::DisableTrns => {
                opts.apply_trns = false;
            }
            Self::HighlightPalette(idx) => {
                opts.highlight_palette_index = Some(*idx);
            }
            Self::HighlightTransparent => {
                opts.highlight_transparent = true;
            }
        }
        opts
    }

    /// Computes effective `CanvasOverlayMode` when this hover preview is active.
    pub fn effective_overlay(&self, base: CanvasOverlayMode) -> CanvasOverlayMode {
        match self {
            Self::TempOverlay(overlay) => *overlay,
            _ => base,
        }
    }
}

/// Sub-tab selected in the Expert Mode right-hand inspector Bento card.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExpertInspectorTab {
    Structured,
    Hex,
    Forensics,
    Diagnostics,
    Repair,
}

/// Drag-and-drop payload when reordering PNG chunks in the Chunk Pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraggedChunk {
    pub chunk_id: ChunkId,
    pub from_index: usize,
    pub label: String,
    pub category: ChunkCategory,
}

/// Drag-and-drop payload when dragging a built-in preset PNG chunk block into the pipeline, canvas, or tabs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraggedPresetBlock {
    pub kind: PresetBlockKind,
    pub chunk_type: ChunkType,
    pub accent_hex: u32,
}

/// Drag-and-drop payload when dragging/swapping palette swatches in PLTE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraggedPaletteEntry {
    pub index: u8,
    pub rgb: [u8; 3],
}

/// Drag-and-drop payload when reordering APNG animation frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraggedApngFrame {
    pub frame_index: usize,
}

/// Maximum width/height accepted by live alignment scrubbing and manual IHDR overrides.
#[allow(dead_code)]
pub const LIVE_ALIGN_MAX_DIM: u32 = 16_384;

fn parse_ihdr_ci(doc: &PngDocument) -> Option<IhdrInfo> {
    doc.parse_ihdr().or_else(|| {
        doc.chunks
            .iter()
            .find(|c| c.chunk_type.0.eq_ignore_ascii_case(b"IHDR"))
            .and_then(|c| IhdrInfo::from_bytes(&c.data).ok())
    })
}

fn parse_ihdr_color_format(doc: &PngDocument) -> (ColorType, u8) {
    parse_ihdr_ci(doc)
        .map(|ih| {
            let bd = if ih.color_type.is_valid_bit_depth(ih.bit_depth) {
                ih.bit_depth
            } else {
                8
            };
            (ih.color_type, bd)
        })
        .unwrap_or((ColorType::Rgba, 8))
}

/// Shared live width/height alignment state synchronized bidirectionally between the Repair
/// drawer ("拖动对齐画布宽高") and the main display canvas (`CanvasView`).
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LiveDimensionAlign {
    pub width: u32,
    pub height: u32,
    pub color_type: ColorType,
    pub bit_depth: u8,
    pub stride_bytes: usize,
    pub expected_idat_bytes: usize,
    pub actual_idat_bytes: Option<usize>,
}

#[allow(dead_code)]
impl LiveDimensionAlign {
    /// Computes a `LiveDimensionAlign` snapshot for `doc` at `(width, height)`, clamping both
    /// axes to `1..=16_384`, reading `(color_type, bit_depth)` safely from `IHDR` (with
    /// case-insensitive `ihdr` fallback), and computing scanline stride and expected IDAT bytes.
    pub fn for_document(
        doc: &PngDocument,
        width: u32,
        height: u32,
        actual_idat_bytes: Option<usize>,
    ) -> Self {
        let clamped_w = width.clamp(1, LIVE_ALIGN_MAX_DIM);
        let clamped_h = height.clamp(1, LIVE_ALIGN_MAX_DIM);
        let (color_type, bit_depth) = parse_ihdr_color_format(doc);
        let stride_bytes = scanline_stride_bytes(color_type, bit_depth, clamped_w);
        let expected_idat_bytes = (clamped_h as usize).saturating_mul(stride_bytes);
        Self {
            width: clamped_w,
            height: clamped_h,
            color_type,
            bit_depth,
            stride_bytes,
            expected_idat_bytes,
            actual_idat_bytes,
        }
    }

    /// Returns `true` when `expected_idat_bytes` exactly equals `actual_idat_bytes`.
    pub fn exact_fit(&self) -> bool {
        self.actual_idat_bytes == Some(self.expected_idat_bytes)
    }

    /// Signed byte difference `expected_idat_bytes - actual_idat_bytes`:
    /// - `0`: exact IDAT fit (`exact_fit() == true`)
    /// - `> 0`: target dimensions expect MORE bytes than present in IDAT (trailing rows transparent)
    /// - `< 0`: target dimensions use FEWER bytes than present in IDAT (unread trailing stream bytes)
    pub fn byte_delta(&self) -> Option<isize> {
        let actual = self.actual_idat_bytes?;
        if self.expected_idat_bytes >= actual {
            let diff = self.expected_idat_bytes - actual;
            Some(diff.min(isize::MAX as usize) as isize)
        } else {
            let diff = actual - self.expected_idat_bytes;
            Some(-(diff.min(isize::MAX as usize) as isize))
        }
    }

    /// Returns the whole-row height `actual_idat_bytes / stride_bytes` clamped to `1..=16_384`
    /// when `actual_idat_bytes` is known (useful for "Auto H" / 按宽算高).
    pub fn auto_fit_height(&self) -> Option<u32> {
        let actual = self.actual_idat_bytes?;
        if self.stride_bytes == 0 {
            return None;
        }
        Some((actual / self.stride_bytes).clamp(1, LIVE_ALIGN_MAX_DIM as usize) as u32)
    }
}

/// Shared Deep Search (深度搜索) spotlight state synchronized between the Forensics drawer
/// and the live display canvas (`CanvasView`).
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveStegoSpotlight {
    pub finding_id: u64,
    pub headline_zh: String,
    pub headline_en: String,
    pub where_zh: String,
    pub where_en: String,
    pub method_zh: String,
    pub method_en: String,
    /// Visual overlay mode used when `target` is [`DeepSearchTarget::PixelRegion`].
    pub visual_mode: StegoOverlayVisualMode,
    /// When `target` carries `preview_png_bytes` (`ChunkStructure` / `PixelBufferCarved`),
    /// toggles rendering the carved hidden PNG directly on canvas.
    pub show_carved_preview: bool,
    pub target: DeepSearchTarget,
}

#[allow(dead_code)]
impl ActiveStegoSpotlight {
    /// Builds an [`ActiveStegoSpotlight`] from a [`DeepSearchFinding`], defaulting to
    /// [`StegoOverlayVisualMode::RegionSpotlight`] and auto-enabling carved PNG preview
    /// for chunk-level hidden images (which have no cover-image pixel bounding box).
    pub fn from_finding(finding: &DeepSearchFinding) -> Self {
        let show_carved_preview = matches!(
            &finding.target,
            DeepSearchTarget::ChunkStructure {
                preview_png_bytes: Some(_),
                ..
            }
        );
        Self {
            finding_id: finding.id,
            headline_zh: finding.headline_zh.clone(),
            headline_en: finding.headline_en.clone(),
            where_zh: finding.where_zh.clone(),
            where_en: finding.where_en.clone(),
            method_zh: finding.method_zh.clone(),
            method_en: finding.method_en.clone(),
            visual_mode: StegoOverlayVisualMode::RegionSpotlight,
            show_carved_preview,
            target: finding.target.clone(),
        }
    }
}

/// Per-tab cached Deep Search report and UI expansion state (persists across tab switches).
#[allow(dead_code)]
#[derive(Clone)]
pub struct DeepSearchTabCache {
    pub doc_fingerprint: u64,
    pub has_decoded_image: bool,
    pub report: DeepSearchReport,
    pub expanded_proof_ids: HashSet<u64>,
    pub stride_noise_expanded: bool,
}

/// Detects an image's container format from raw magic bytes first, falling back to file extension.
#[allow(dead_code)]
pub fn detect_image_format(bytes: &[u8], path: Option<&Path>) -> ImageSourceFormat {
    const PNG_SIG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

    if bytes.starts_with(&PNG_SIG) {
        return ImageSourceFormat::Png;
    }
    if bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF {
        return ImageSourceFormat::Jpeg;
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return ImageSourceFormat::Webp;
    }
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return ImageSourceFormat::Gif;
    }
    if bytes.starts_with(b"BM") {
        return ImageSourceFormat::Bmp;
    }
    if bytes.starts_with(&[b'I', b'I', 0x2A, 0x00]) || bytes.starts_with(&[b'M', b'M', 0x00, 0x2A])
    {
        return ImageSourceFormat::Tiff;
    }

    if let Some(ext) = path
        .and_then(|p| p.extension())
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
    {
        return match ext.as_str() {
            "png" | "apng" => ImageSourceFormat::Png,
            "jpg" | "jpeg" | "jpe" | "jfif" => ImageSourceFormat::Jpeg,
            "webp" => ImageSourceFormat::Webp,
            "gif" => ImageSourceFormat::Gif,
            "bmp" | "dib" => ImageSourceFormat::Bmp,
            "tif" | "tiff" => ImageSourceFormat::Tiff,
            _ => ImageSourceFormat::Other,
        };
    }

    ImageSourceFormat::Other
}

fn title_with_png_extension(title: &str) -> String {
    let trimmed = title.trim();
    if trimmed.is_empty() {
        return "converted.png".to_string();
    }
    match Path::new(trimmed).file_stem().and_then(|s| s.to_str()) {
        Some(stem) if !stem.is_empty() => format!("{stem}.png"),
        _ => format!("{trimmed}.png"),
    }
}

/// Formats UTC Unix epoch seconds as ISO-8601 UTC (`YYYY-MM-DDTHH:MM:SSZ`) using Howard Hinnant's
/// pure-Rust civil-from-days conversion.
pub fn format_epoch_secs_utc(epoch_secs: i64) -> String {
    let days = epoch_secs.div_euclid(86_400);
    let sod = epoch_secs.rem_euclid(86_400) as u64;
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
    let year = y + if m <= 2 { 1 } else { 0 };
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Formats a `SystemTime` as ISO-8601 UTC (`YYYY-MM-DDTHH:MM:SSZ`).
pub fn format_system_time_utc(time: SystemTime) -> Option<String> {
    let epoch_secs: i64 = match time.duration_since(UNIX_EPOCH) {
        Ok(d) => i64::try_from(d.as_secs()).ok()?,
        Err(e) => {
            let secs = i64::try_from(e.duration().as_secs()).ok()?;
            if e.duration().subsec_nanos() > 0 {
                -(secs.checked_add(1)?)
            } else {
                -secs
            }
        }
    };
    Some(format_epoch_secs_utc(epoch_secs))
}

/// Captures OS filesystem metadata (`file_name`, `file_size`, `os_created_utc`, `os_modified_utc`)
/// for a local file path, preserving the exact original filename (including spoofed extensions).
pub fn file_context_from_path(path: &Path, fallback_size: Option<u64>) -> FileContextHint {
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_string);
    let meta = std::fs::metadata(path).ok();
    let file_size = meta.as_ref().map(|m| m.len()).or(fallback_size);
    let os_created_utc = meta
        .as_ref()
        .and_then(|m| m.created().ok())
        .and_then(format_system_time_utc);
    let os_modified_utc = meta
        .as_ref()
        .and_then(|m| m.modified().ok())
        .and_then(format_system_time_utc);
    FileContextHint {
        file_name,
        file_size,
        os_created_utc,
        os_modified_utc,
    }
}

fn compute_tab_content_fingerprint(tab: &DocumentTab) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    let mut hasher = DefaultHasher::new();
    if tab.is_png() {
        tab.doc.signature_valid.hash(&mut hasher);
        tab.doc.chunks.len().hash(&mut hasher);
        for chunk in &tab.doc.chunks {
            chunk.id.hash(&mut hasher);
            chunk.chunk_type.0.hash(&mut hasher);
            chunk.crc.hash(&mut hasher);
            chunk.crc_valid.hash(&mut hasher);
            chunk.data.len().hash(&mut hasher);
            compute_crc(&chunk.chunk_type.0, &chunk.data).hash(&mut hasher);
        }
        tab.doc.trailing_data.len().hash(&mut hasher);
        compute_crc(b"TRAI", &tab.doc.trailing_data).hash(&mut hasher);
    } else {
        std::mem::discriminant(&tab.source_format).hash(&mut hasher);
        if let Some(bytes) = tab.raw_source_bytes.as_deref() {
            bytes.len().hash(&mut hasher);
            compute_crc(b"GENI", bytes).hash(&mut hasher);
        } else if let Some(dec) = tab.mod_decode.as_ref() {
            dec.image.width.hash(&mut hasher);
            dec.image.height.hash(&mut hasher);
            dec.image.pixels.len().hash(&mut hasher);
            compute_crc(b"RGBA", &dec.image.pixels).hash(&mut hasher);
        }
    }
    hasher.finish()
}

/// Per-tab cached 8-pillar Authenticity Forensics report and rendered tamper overlay buffers.
#[allow(dead_code)]
#[derive(Clone)]
pub struct AuthenticityTabCache {
    pub revision: u64,
    pub doc_fingerprint: u64,
    pub has_decoded_image: bool,
    pub neural_config_key: String,
    pub neural_running: bool,
    pub neural_error: Option<String>,
    pub ensemble_running: bool,
    pub ensemble_progress_text: Option<String>,
    pub ensemble_error: Option<String>,
    pub ela_quality: u8,
    pub ela_scale: f32,
    pub report: AuthenticityReport,
    pub cached_ela_rgba: Option<RgbaImageBuffer>,
    pub cached_block_grid_rgba: Option<RgbaImageBuffer>,
    pub cached_copy_move_rgba: Option<RgbaImageBuffer>,
    pub cached_neural_local_rgba: Option<RgbaImageBuffer>,
}

/// Per-tab cached AI detection report and drawer UI state (persists across tab switches).
#[allow(dead_code)]
#[derive(Clone)]
pub struct AiDetectTabCache {
    pub doc_fingerprint: u64,
    pub has_decoded_image: bool,
    pub report: AiDetectionReport,
    pub details_expanded: bool,
    pub strip_stealth_alpha: bool,
    /// Tracks which `(preset, custom_path, logit_index, tta)` configuration has already been fused
    /// into `report`, so changing model or TTA triggers a fresh background ONNX inference.
    pub neural_config_key: Option<String>,
    /// True while a background ONNX neural inference pass is running for this tab.
    pub neural_running: bool,
    /// Most recent ONNX inference error message for this tab, if any.
    pub neural_error: Option<String>,
}

#[allow(dead_code)]
impl AiDetectTabCache {
    pub fn new(
        doc_fingerprint: u64,
        has_decoded_image: bool,
        report: AiDetectionReport,
        details_expanded: bool,
        strip_stealth_alpha: bool,
    ) -> Self {
        Self {
            doc_fingerprint,
            has_decoded_image,
            report,
            details_expanded,
            strip_stealth_alpha,
            neural_config_key: None,
            neural_running: false,
            neural_error: None,
        }
    }
}

/// Compact similarity metric summary displayed on the canvas toolbar and A/B comparison badge.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
pub struct CompareSimilaritySummary {
    pub name_b: String,
    pub overall_score: f32,
    pub ssim_pct: f32,
    pub phash_similarity_pct: f32,
    pub verdict: SimilarityVerdict,
    pub dims_matched: bool,
}

#[allow(dead_code)]
impl CompareSimilaritySummary {
    /// Builds a compact canvas comparison summary from a full [`SimilarityReport`].
    pub fn from_report(name_b: impl Into<String>, report: &SimilarityReport) -> Self {
        Self {
            name_b: name_b.into(),
            overall_score: report.overall_score,
            ssim_pct: report.ssim_pct,
            phash_similarity_pct: report.phash_similarity_pct,
            verdict: report.verdict,
            dims_matched: report.dims_matched,
        }
    }
}

/// Complete document, undo history, viewport, and GPU texture cache state for one open image tab.
#[derive(Clone)]
pub struct DocumentTab {
    pub id: u64,
    pub title: String,
    pub file_path: Option<PathBuf>,
    /// Original container format (`Png` for full chunk-editable tabs; `Jpeg`/`Webp`/etc. for generic image tabs).
    pub source_format: ImageSourceFormat,
    /// External filesystem metadata hint (original filename, byte size, OS created/modified UTC).
    pub file_context: FileContextHint,
    pub is_sample: bool,
    pub dirty: bool,

    pub original_doc: PngDocument,
    pub doc: PngDocument,
    /// Exact original source bytes loaded from disk, drag-drop, or extraction,
    /// preserved for raw byte-level PNG repair (FTP CRLF repair, chunk length resync, etc.).
    pub raw_source_bytes: Option<Vec<u8>>,
    pub undo_stack: Vec<(String, PngDocument)>,
    pub redo_stack: Vec<(String, PngDocument)>,

    pub selected_chunk_id: Option<ChunkId>,
    /// Multi-selected chunk IDs for Chunk Manager batch mute/delete/export operations.
    #[allow(dead_code)]
    pub selected_chunk_ids: HashSet<ChunkId>,
    pub safety_mode: EditSafetyMode,
    /// Non-destructively muted chunk IDs skipped during preview decoding (kept synced with `preview_options.disabled_chunk_ids`).
    pub muted_chunk_ids: Vec<ChunkId>,

    pub preview_options: PreviewOptions,
    pub compare_mode: CompareMode,
    pub overlay_mode: CanvasOverlayMode,
    pub hover_preview: HoverPreviewEffect,
    /// Shared live width/height alignment override rendered directly in `CanvasView` while active.
    pub live_align: Option<LiveDimensionAlign>,
    /// Active Deep Search (深度搜索) steganography spotlight rendered directly on `CanvasView`.
    pub stego_spotlight: Option<ActiveStegoSpotlight>,
    /// Per-tab cached Deep Search report and expanded proof state (survives tab switches).
    #[allow(dead_code)]
    pub deep_search_cache: Option<DeepSearchTabCache>,
    /// Per-tab cached AI detection report and drawer toggle state (survives tab switches).
    #[allow(dead_code)]
    pub ai_detect_cache: Option<AiDetectTabCache>,
    /// Per-tab cached 8-pillar Authenticity Forensics report and rendered tamper overlays.
    #[allow(dead_code)]
    pub authenticity_cache: Option<AuthenticityTabCache>,
    /// Active sub-tab in the Authenticity Forensics drawer (persists per tab).
    #[allow(dead_code)]
    pub authenticity_subtab: AuthenticitySubTab,
    /// Active forensic visual overlay rendered on the main canvas (persists per tab).
    #[allow(dead_code)]
    pub forensic_overlay: ForensicCanvasOverlay,
    /// Per-tab ELA JPEG re-compression quality parameter (`50..=98`, default `90`).
    #[allow(dead_code)]
    pub ela_quality: u8,
    /// Per-tab ELA visual amplification scale (`1.0..=40.0`, default `15.0`).
    #[allow(dead_code)]
    pub ela_scale: f32,
    /// Monotonic document-content revision (bumped only on document edits, never on overlay toggles).
    pub content_revision: u64,
    /// Per-tab Stegsolve-style custom LSB extraction configuration.
    #[allow(dead_code)]
    pub custom_lsb_config: CustomLsbConfig,
    /// Per-tab cached result of custom LSB extraction (invalidated on document mutation).
    #[allow(dead_code)]
    pub custom_lsb_result: Option<CustomLsbResult>,
    /// Log of repair actions from the most recent auto-repair run on this tab.
    #[allow(dead_code)]
    pub last_repair_actions: Vec<RepairActionLog>,

    pub split_ratio: f32,
    pub zoom: f32,
    pub pan_x: f32,
    pub pan_y: f32,
    pub fit_to_view: bool,
    pub hold_original: bool,
    pub pixel_sample: Option<PixelInspectorSample>,

    /// Optional external image loaded for side-by-side / split / diff comparison.
    pub compare_external: Option<(String, RgbaImageBuffer, Arc<RenderImage>)>,
    /// Alignment strategy used when comparing images of differing dimensions.
    #[allow(dead_code)]
    pub similarity_align_mode: SimilarityAlignMode,
    /// Cached compact similarity summary for the active external A/B comparison image.
    #[allow(dead_code)]
    pub compare_similarity_summary: Option<CompareSimilaritySummary>,

    pub apng_playing: bool,
    pub apng_frame_index: usize,

    // Decoded CPU buffers + cached GPU textures
    pub orig_decode: Option<DecodeOutput>,
    pub mod_decode: Option<DecodeOutput>,
    pub orig_img: Option<Arc<RenderImage>>,
    pub mod_img: Option<Arc<RenderImage>>,
    pub diff_img: Option<Arc<RenderImage>>,
    pub overlay_img: Option<Arc<RenderImage>>,
    pub hover_img: Option<Arc<RenderImage>>,

    /// Old GPU textures queued for safe disposal via `window.drop_image(...)`.
    pub stale_images: Vec<Arc<RenderImage>>,

    /// Monotonic revision bumped whenever document, preview options, or overlay change.
    pub render_revision: u64,
    /// Monotonic revision bumped whenever `hover_preview` changes.
    pub hover_revision: u64,
    /// Last `render_revision` decoded & uploaded to GPU textures.
    pub cached_render_revision: u64,
    /// Last `hover_revision` decoded & uploaded to `hover_img`.
    pub cached_hover_revision: u64,
    /// Maximum undo entries retained per tab.
    pub max_undo_steps: usize,
}

impl DocumentTab {
    /// Creates a new document tab initialized from a parsed or generated `PngDocument`.
    pub fn new(
        id: u64,
        title: impl Into<String>,
        file_path: Option<PathBuf>,
        is_sample: bool,
        doc: PngDocument,
    ) -> Self {
        let initial_chunk = doc.chunks.first().map(|c| c.id);
        let title_str = title.into();
        let file_context = match file_path.as_deref() {
            Some(path) => file_context_from_path(path, None),
            None => FileContextHint {
                file_name: Some(title_str.clone()),
                ..FileContextHint::default()
            },
        };
        Self {
            id,
            title: title_str,
            file_path,
            source_format: ImageSourceFormat::Png,
            file_context,
            is_sample,
            dirty: false,

            original_doc: doc.clone(),
            doc,
            raw_source_bytes: None,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),

            selected_chunk_id: initial_chunk,
            selected_chunk_ids: HashSet::new(),
            safety_mode: EditSafetyMode::Guided,
            muted_chunk_ids: Vec::new(),

            preview_options: PreviewOptions::default(),
            compare_mode: CompareMode::SingleModified,
            overlay_mode: CanvasOverlayMode::Normal,
            hover_preview: HoverPreviewEffect::None,
            live_align: None,
            stego_spotlight: None,
            deep_search_cache: None,
            ai_detect_cache: None,
            authenticity_cache: None,
            authenticity_subtab: AuthenticitySubTab::Overview,
            forensic_overlay: ForensicCanvasOverlay::None,
            ela_quality: DEFAULT_ELA_QUALITY,
            ela_scale: DEFAULT_ELA_SCALE,
            content_revision: 1,
            custom_lsb_config: CustomLsbConfig::default(),
            custom_lsb_result: None,
            last_repair_actions: Vec::new(),

            split_ratio: 0.5,
            zoom: 1.0,
            pan_x: 0.0,
            pan_y: 0.0,
            fit_to_view: true,
            hold_original: false,
            pixel_sample: None,

            compare_external: None,
            similarity_align_mode: SimilarityAlignMode::ResizeToA,
            compare_similarity_summary: None,

            apng_playing: false,
            apng_frame_index: 0,

            orig_decode: None,
            mod_decode: None,
            orig_img: None,
            mod_img: None,
            diff_img: None,
            overlay_img: None,
            hover_img: None,
            stale_images: Vec::new(),

            render_revision: 1,
            hover_revision: 0,
            cached_render_revision: 0,
            cached_hover_revision: 0,
            max_undo_steps: 64,
        }
    }

    /// Returns `true` when this tab holds a native chunk-editable PNG document.
    pub fn is_png(&self) -> bool {
        self.source_format == ImageSourceFormat::Png
    }

    /// Invalidates per-tab derived forensics caches and canvas spotlight when `self.doc` changes.
    fn invalidate_forensics_caches(&mut self) {
        self.content_revision = self.content_revision.saturating_add(1);
        self.deep_search_cache = None;
        self.ai_detect_cache = None;
        self.authenticity_cache = None;
        self.custom_lsb_result = None;
        self.compare_similarity_summary = None;
        self.clear_stego_spotlight();
    }

    /// Removes multi-selected chunk IDs no longer present in `self.doc`.
    pub fn prune_selected_chunks(&mut self) {
        self.selected_chunk_ids
            .retain(|id| self.doc.chunk_by_id(*id).is_some());
    }

    /// Commits a document mutation, pushing the previous state onto the undo stack.
    pub fn push_edit(&mut self, label: impl Into<String>, new_doc: PngDocument) {
        self.live_align = None;
        if self.doc == new_doc {
            self.clear_stego_spotlight();
            return;
        }
        self.invalidate_forensics_caches();
        let prev = std::mem::replace(&mut self.doc, new_doc);
        self.undo_stack.push((label.into(), prev));
        if self.undo_stack.len() > self.max_undo_steps {
            let overflow = self.undo_stack.len() - self.max_undo_steps;
            self.undo_stack.drain(0..overflow);
        }
        self.redo_stack.clear();
        self.dirty = self.doc != self.original_doc;

        // Keep selection valid if the selected chunk was removed.
        if let Some(sel) = self.selected_chunk_id {
            if self.doc.chunk_by_id(sel).is_none() {
                self.selected_chunk_id = self.doc.chunks.first().map(|c| c.id);
            }
        }
        self.prune_muted_chunks();
        self.prune_selected_chunks();
        self.mark_dirty_render();
    }

    /// Replaces the current document without creating a new undo step (e.g. live scrubbing preview).
    pub fn apply_live_doc(&mut self, new_doc: PngDocument) {
        if self.doc == new_doc {
            return;
        }
        self.live_align = None;
        self.invalidate_forensics_caches();
        self.doc = new_doc;
        self.dirty = self.doc != self.original_doc;
        if let Some(sel) = self.selected_chunk_id {
            if self.doc.chunk_by_id(sel).is_none() {
                self.selected_chunk_id = self.doc.chunks.first().map(|c| c.id);
            }
        }
        self.prune_muted_chunks();
        self.prune_selected_chunks();
        self.mark_dirty_render();
    }

    /// Reverts the most recent edit, returning its label if an undo step existed.
    pub fn undo(&mut self) -> Option<String> {
        let (label, prev_doc) = self.undo_stack.pop()?;
        self.live_align = None;
        self.invalidate_forensics_caches();
        let current = std::mem::replace(&mut self.doc, prev_doc);
        self.redo_stack.push((label.clone(), current));
        self.dirty = self.doc != self.original_doc;
        if let Some(sel) = self.selected_chunk_id {
            if self.doc.chunk_by_id(sel).is_none() {
                self.selected_chunk_id = self.doc.chunks.first().map(|c| c.id);
            }
        }
        self.prune_muted_chunks();
        self.prune_selected_chunks();
        self.mark_dirty_render();
        Some(label)
    }

    /// Re-applies the most recently undone edit, returning its label if available.
    pub fn redo(&mut self) -> Option<String> {
        let (label, next_doc) = self.redo_stack.pop()?;
        self.live_align = None;
        self.invalidate_forensics_caches();
        let current = std::mem::replace(&mut self.doc, next_doc);
        self.undo_stack.push((label.clone(), current));
        self.dirty = self.doc != self.original_doc;
        if let Some(sel) = self.selected_chunk_id {
            if self.doc.chunk_by_id(sel).is_none() {
                self.selected_chunk_id = self.doc.chunks.first().map(|c| c.id);
            }
        }
        self.prune_muted_chunks();
        self.prune_selected_chunks();
        self.mark_dirty_render();
        Some(label)
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    /// Marks the tab cleanly saved on disk without losing the original Before/After baseline.
    pub fn mark_saved(&mut self, saved_path: Option<PathBuf>) {
        if let Some(path) = saved_path {
            if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                self.title = name.to_string();
            }
            self.file_context = file_context_from_path(&path, Some(self.estimated_disk_size() as u64));
            self.file_path = Some(path);
            self.is_sample = false;
        }
        self.dirty = false;
    }

    /// Bumps `render_revision` so the canvas pipeline knows to re-decode and re-upload GPU textures.
    pub fn mark_dirty_render(&mut self) {
        self.render_revision = self.render_revision.saturating_add(1);
    }

    /// Returns true if GPU textures are out of sync with `render_revision`.
    pub fn needs_render_refresh(&self) -> bool {
        self.cached_render_revision != self.render_revision
    }

    /// Returns true if the hover preview texture needs rebuilding.
    pub fn needs_hover_refresh(&self) -> bool {
        self.cached_hover_revision != self.hover_revision
    }

    /// Updates `hover_preview` and queues old hover texture disposal only when changed.
    pub fn set_hover_preview(&mut self, effect: HoverPreviewEffect) {
        if self.hover_preview == effect {
            return;
        }
        self.hover_preview = effect;
        if !self.hover_preview.is_active() {
            self.replace_hover_img(None);
        }
        self.hover_revision = self.hover_revision.saturating_add(1);
    }

    /// Clears any active hover preview effect.
    pub fn clear_hover_preview(&mut self) {
        self.set_hover_preview(HoverPreviewEffect::None);
    }

    /// Updates `live_align` for this tab, clamping `(width, height)` to `1..=16_384` and
    /// preserving any previously known `actual_idat_bytes` when `None` is passed.
    #[allow(dead_code)]
    pub fn set_live_align(&mut self, width: u32, height: u32, actual_idat_bytes: Option<usize>) {
        self.clear_stego_spotlight();
        let resolved_actual =
            actual_idat_bytes.or_else(|| self.live_align.and_then(|align| align.actual_idat_bytes));
        self.live_align = Some(LiveDimensionAlign::for_document(
            &self.doc,
            width,
            height,
            resolved_actual,
        ));
    }

    /// Exits live dimension alignment mode for this tab.
    #[allow(dead_code)]
    pub fn clear_live_align(&mut self) {
        self.live_align = None;
    }

    /// Activates a Deep Search steganography spotlight on this tab, clearing any conflicting
    /// `live_align` state and synchronizing APNG offset-plot / flash-frame controls.
    #[allow(dead_code)]
    pub fn set_stego_spotlight(&mut self, spotlight: ActiveStegoSpotlight) {
        self.live_align = None;
        match &spotlight.target {
            DeepSearchTarget::ApngOffsetPlot { .. } => {
                if self.overlay_mode != CanvasOverlayMode::ApngOffsetPlot {
                    self.overlay_mode = CanvasOverlayMode::ApngOffsetPlot;
                    self.mark_dirty_render();
                }
            }
            DeepSearchTarget::ApngFlashFrames { frame_indices, .. } => {
                if self.overlay_mode == CanvasOverlayMode::ApngOffsetPlot {
                    self.overlay_mode = CanvasOverlayMode::Normal;
                    self.mark_dirty_render();
                }
                if let Some(&first_frame) = frame_indices.first() {
                    self.apng_frame_index = first_frame;
                }
                self.apng_playing = false;
            }
            _ => {
                if self.overlay_mode == CanvasOverlayMode::ApngOffsetPlot {
                    self.overlay_mode = CanvasOverlayMode::Normal;
                    self.mark_dirty_render();
                }
            }
        }
        self.stego_spotlight = Some(spotlight);
    }

    /// Updates the visual rendering mode of the active stego spotlight in place.
    #[allow(dead_code)]
    pub fn set_stego_spotlight_mode(&mut self, mode: StegoOverlayVisualMode) {
        if let Some(spotlight) = self.stego_spotlight.as_mut() {
            spotlight.visual_mode = mode;
        }
    }

    /// Flips `show_carved_preview` on the active stego spotlight in place.
    #[allow(dead_code)]
    pub fn toggle_stego_carved_preview(&mut self) {
        if let Some(spotlight) = self.stego_spotlight.as_mut() {
            spotlight.show_carved_preview = !spotlight.show_carved_preview;
        }
    }

    /// Clears the active Deep Search spotlight, restoring `CanvasOverlayMode::Normal` if
    /// `ApngOffsetPlot` was active.
    #[allow(dead_code)]
    pub fn clear_stego_spotlight(&mut self) {
        self.stego_spotlight = None;
        if self.overlay_mode == CanvasOverlayMode::ApngOffsetPlot {
            self.overlay_mode = CanvasOverlayMode::Normal;
            self.mark_dirty_render();
        }
    }

    /// Resets `CanvasOverlayMode::AiVisual(_)` and `ForensicCanvasOverlay` back to normal
    /// and marks dirty without clearing `ai_detect_cache` or `authenticity_cache`.
    #[allow(dead_code)]
    pub fn clear_ai_visual_overlay(&mut self) {
        let mut dirty = false;
        if matches!(self.overlay_mode, CanvasOverlayMode::AiVisual(_)) {
            self.overlay_mode = CanvasOverlayMode::Normal;
            dirty = true;
        }
        if self.forensic_overlay != ForensicCanvasOverlay::None {
            self.forensic_overlay = ForensicCanvasOverlay::None;
            dirty = true;
        }
        if dirty {
            self.mark_dirty_render();
        }
    }

    /// Synchronizes `preview_options.disabled_chunk_ids` from `muted_chunk_ids`.
    fn sync_muted_preview_options(&mut self) {
        self.preview_options.disabled_chunk_ids = self.muted_chunk_ids.clone();
    }

    /// Returns true if `chunk_id` is currently muted in live preview.
    #[allow(dead_code)]
    pub fn is_chunk_muted(&self, chunk_id: ChunkId) -> bool {
        self.muted_chunk_ids.contains(&chunk_id)
    }

    /// Toggles non-destructive mute state for `chunk_id`, keeping `preview_options.disabled_chunk_ids`
    /// in sync and marking the tab dirty for re-render. Returns `true` if now muted.
    pub fn toggle_chunk_mute(&mut self, chunk_id: ChunkId) -> bool {
        let now_muted = if let Some(pos) = self.muted_chunk_ids.iter().position(|&id| id == chunk_id)
        {
            self.muted_chunk_ids.remove(pos);
            false
        } else {
            self.muted_chunk_ids.push(chunk_id);
            true
        };
        self.sync_muted_preview_options();
        self.mark_dirty_render();
        now_muted
    }

    /// Unmutes all chunks, syncing `preview_options.disabled_chunk_ids` and marking dirty if changed.
    pub fn clear_muted_chunks(&mut self) {
        let changed = !self.muted_chunk_ids.is_empty()
            || !self.preview_options.disabled_chunk_ids.is_empty();
        self.muted_chunk_ids.clear();
        self.sync_muted_preview_options();
        if changed {
            self.mark_dirty_render();
        }
    }

    /// Removes muted chunk IDs no longer present in `self.doc`, keeping `preview_options.disabled_chunk_ids`
    /// in sync and marking dirty if anything changed.
    pub fn prune_muted_chunks(&mut self) {
        let before_len = self.muted_chunk_ids.len();
        self.muted_chunk_ids
            .retain(|id| self.doc.chunk_by_id(*id).is_some());
        let changed = self.muted_chunk_ids.len() != before_len
            || self.preview_options.disabled_chunk_ids != self.muted_chunk_ids;
        self.sync_muted_preview_options();
        if changed {
            self.mark_dirty_render();
        }
    }

    /// Sets a live drag-simulation preview, deduplicating repeated hovers on the same
    /// `(source_key, slot_key, tone)` so pointer movement inside one drop slot does not re-decode.
    pub fn set_drag_simulation(&mut self, sim: LiveDragPreview) {
        if matches!(
            &self.hover_preview,
            HoverPreviewEffect::DragSimulation(cur)
                if cur.source_key == sim.source_key
                    && cur.slot_key == sim.slot_key
                    && cur.tone == sim.tone
        ) {
            return;
        }
        self.hover_preview = HoverPreviewEffect::DragSimulation(Box::new(sim));
        self.hover_revision = self.hover_revision.saturating_add(1);
    }

    /// Clears `hover_preview` only when it is currently an active `DragSimulation`.
    pub fn clear_drag_simulation(&mut self) {
        if matches!(self.hover_preview, HoverPreviewEffect::DragSimulation(_)) {
            self.set_hover_preview(HoverPreviewEffect::None);
        }
    }

    /// Queues an `Arc<RenderImage>` for safe VRAM cleanup via `drain_stale_images(window)`.
    pub fn queue_stale_image(&mut self, img: Option<Arc<RenderImage>>) {
        if let Some(handle) = img {
            self.stale_images.push(handle);
        }
    }

    pub fn replace_orig_img(&mut self, img: Option<Arc<RenderImage>>) {
        let old = std::mem::replace(&mut self.orig_img, img);
        self.queue_stale_image(old);
    }

    pub fn replace_mod_img(&mut self, img: Option<Arc<RenderImage>>) {
        let old = std::mem::replace(&mut self.mod_img, img);
        self.queue_stale_image(old);
    }

    pub fn replace_diff_img(&mut self, img: Option<Arc<RenderImage>>) {
        let old = std::mem::replace(&mut self.diff_img, img);
        self.queue_stale_image(old);
    }

    pub fn replace_overlay_img(&mut self, img: Option<Arc<RenderImage>>) {
        let old = std::mem::replace(&mut self.overlay_img, img);
        self.queue_stale_image(old);
    }

    pub fn replace_hover_img(&mut self, img: Option<Arc<RenderImage>>) {
        let old = std::mem::replace(&mut self.hover_img, img);
        self.queue_stale_image(old);
    }

    pub fn set_compare_external(
        &mut self,
        external: Option<(String, RgbaImageBuffer, Arc<RenderImage>)>,
    ) {
        let clearing = external.is_none();
        if let Some((_, _, old_img)) = std::mem::replace(&mut self.compare_external, external) {
            self.stale_images.push(old_img);
        }
        if clearing {
            self.compare_similarity_summary = None;
        }
        self.mark_dirty_render();
    }

    /// Uploads `buf` to a GPUI `RenderImage`, replaces `compare_external`, queues any replaced
    /// GPU texture onto `stale_images` for VRAM-safe drop, and marks the tab dirty.
    #[allow(dead_code)]
    pub fn set_compare_external_rgba(&mut self, name: String, buf: RgbaImageBuffer) {
        let render_img = rgba_to_render_image(&buf);
        if let Some((_, _, old_img)) = self.compare_external.replace((name, buf, render_img)) {
            self.stale_images.push(old_img);
        }
        self.compare_similarity_summary = None;
        self.mark_dirty_render();
    }

    /// Clears `compare_external` and `compare_similarity_summary`, queues any previous external
    /// GPU texture onto `stale_images`, resets `compare_mode` to `CompareMode::SingleModified`,
    /// and marks the tab dirty.
    #[allow(dead_code)]
    pub fn clear_compare_external(&mut self) {
        if let Some((_, _, old_img)) = self.compare_external.take() {
            self.stale_images.push(old_img);
        }
        self.compare_similarity_summary = None;
        self.compare_mode = CompareMode::SingleModified;
        self.mark_dirty_render();
    }

    /// Moves every cached `Arc<RenderImage>` into `stale_images` (call before closing a tab).
    pub fn clear_all_cached_images(&mut self) {
        self.replace_orig_img(None);
        self.replace_mod_img(None);
        self.replace_diff_img(None);
        self.replace_overlay_img(None);
        self.replace_hover_img(None);
        if let Some((_, _, old_ext)) = self.compare_external.take() {
            self.stale_images.push(old_ext);
        }
        self.compare_similarity_summary = None;
    }

    /// Frees all queued stale GPU textures on the active window (`window.drop_image`).
    ///
    /// IMPORTANT: Always call this outside of `paint` (e.g. in render or event handlers).
    pub fn drain_stale_images(&mut self, window: &mut Window) {
        for stale in self.stale_images.drain(..) {
            let _ = window.drop_image(stale);
        }
    }

    /// Resets canvas zoom and pan back to fit-to-viewport mode.
    pub fn reset_view(&mut self) {
        self.zoom = 1.0;
        self.pan_x = 0.0;
        self.pan_y = 0.0;
        self.fit_to_view = true;
    }

    /// Sets explicit zoom factor (clamped to `0.1x..=32.0x`) and exits fit-to-view mode.
    pub fn set_zoom(&mut self, zoom: f32) {
        self.zoom = zoom.clamp(0.1, 32.0);
        self.fit_to_view = false;
    }

    /// Sets the split-compare divider ratio (clamped to `0.02..=0.98`).
    pub fn set_split_ratio(&mut self, ratio: f32) {
        self.split_ratio = ratio.clamp(0.02, 0.98);
    }

    /// Returns the currently selected `PngChunk`, if any.
    pub fn selected_chunk(&self) -> Option<&PngChunk> {
        self.selected_chunk_id
            .and_then(|id| self.doc.chunk_by_id(id))
    }

    /// Estimated serialized disk size in bytes of the current `doc` (or raw source bytes for non-PNG tabs).
    pub fn estimated_disk_size(&self) -> usize {
        if !self.is_png() {
            return self.raw_source_bytes.as_ref().map_or(0, Vec::len);
        }
        8 + self
            .doc
            .chunks
            .iter()
            .map(PngChunk::total_disk_len)
            .sum::<usize>()
            + self.doc.trailing_data.len()
    }

    /// Estimated serialized disk size in bytes of `original_doc` (or raw source bytes for non-PNG tabs).
    pub fn original_disk_size(&self) -> usize {
        if !self.is_png() {
            return self.raw_source_bytes.as_ref().map_or(0, Vec::len);
        }
        8 + self
            .original_doc
            .chunks
            .iter()
            .map(PngChunk::total_disk_len)
            .sum::<usize>()
            + self.original_doc.trailing_data.len()
    }
}

/// Live GitHub update check, download, and self-update lifecycle state.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum UpdateState {
    #[default]
    Idle,
    Checking,
    UpToDate {
        current: String,
        release: ReleaseInfo,
    },
    NoReleasesYet {
        current: String,
    },
    Available {
        current: String,
        release: ReleaseInfo,
    },
    Downloading {
        release: ReleaseInfo,
        downloaded_bytes: u64,
        total_bytes: Option<u64>,
    },
    ReadyToInstall {
        release: ReleaseInfo,
        downloaded_path: PathBuf,
    },
    Error(String),
}

impl UpdateState {
    /// Returns `true` when an update is available to download or ready to install.
    pub const fn has_actionable_update(&self) -> bool {
        matches!(self, Self::Available { .. } | Self::ReadyToInstall { .. })
    }

    /// Returns `true` while an asynchronous check or download is currently in flight.
    pub const fn is_busy(&self) -> bool {
        matches!(self, Self::Checking | Self::Downloading { .. })
    }
}

/// Live download progress state for ONNX Runtime DLL and AI detection models.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum AiModelDownloadState {
    #[default]
    Idle,
    Downloading {
        preset: AiModelPreset,
        stage: DownloadStage,
        downloaded_bytes: u64,
        total_bytes: Option<u64>,
        /// Optional localized stage override label (used for multi-model ensemble bundle downloads).
        stage_label_zh: Option<String>,
        stage_label_en: Option<String>,
        /// `true` when downloading the recommended multi-model ensemble bundle rather than a single preset.
        is_ensemble_bundle: bool,
    },
    Error(String),
}

#[allow(dead_code)]
impl AiModelDownloadState {
    pub const fn is_downloading(&self) -> bool {
        matches!(self, Self::Downloading { .. })
    }

    pub const fn is_downloading_bundle(&self) -> bool {
        matches!(
            self,
            Self::Downloading {
                is_ensemble_bundle: true,
                ..
            }
        )
    }

    pub fn display_stage_label(&self, lang: Lang) -> Option<&str> {
        match self {
            Self::Downloading {
                stage,
                stage_label_zh,
                stage_label_en,
                ..
            } => Some(match lang {
                Lang::Zh => stage_label_zh
                    .as_deref()
                    .unwrap_or_else(|| stage.label_zh()),
                Lang::En => stage_label_en
                    .as_deref()
                    .unwrap_or_else(|| stage.label_en()),
            }),
            Self::Idle | Self::Error(_) => None,
        }
    }
}

/// Global UI preferences shared across all open document tabs.
#[derive(Debug, Clone)]
pub struct GlobalUiPrefs {
    pub theme_mode: ThemeMode,
    /// Smoothly animated theme interpolation value (`0.0` = Light, `1.0` = Dark).
    pub theme_progress: f32,
    pub lang: Lang,
    pub workspace_mode: WorkspaceMode,
    pub expert_inspector_tab: ExpertInspectorTab,
    /// Active V2 far-left Icon Rail tool tab.
    pub active_rail_tab: ToolRailTab,
    /// Whether the V2 single-focus side drawer is currently expanded.
    pub drawer_open: bool,
    /// Whether progressive Expert Details (hex dump, byte offsets, CRC details, free experiment) are revealed.
    pub expert_details_open: bool,
    /// Whether the native V2 Settings modal is currently open.
    pub settings_open: bool,
    /// Active Dedicated Chunk Editor Modal state (`None` when closed).
    #[allow(dead_code)]
    pub chunk_editor_modal: Option<ChunkEditorModalState>,
    /// Whether the Scanline Filter Workbench modal is currently open.
    #[allow(dead_code)]
    pub scanline_modal_open: bool,
    /// Selected scanline row index inside the Scanline Filter Workbench modal.
    #[allow(dead_code)]
    pub scanline_selected_row: Option<usize>,
    /// Whether the Image Similarity Comparison modal is currently open.
    #[allow(dead_code)]
    pub similarity_modal_open: bool,
    /// Whether to silently check GitHub Releases shortly after app startup.
    pub auto_check_updates: bool,
    /// Whether GitHub pre-release versions are included when checking for updates.
    pub check_prereleases: bool,
    /// Default edit safety mode assigned to newly opened document tabs.
    pub default_safety_mode: EditSafetyMode,
    /// Selected ONNX neural AI detection model preset.
    pub ai_model_preset: AiModelPreset,
    /// Whether to use the Hugging Face China mirror (`hf-mirror.com`) for model downloads.
    pub ai_use_cn_mirror: bool,
    /// Whether Multi-Crop Test-Time Augmentation (TTA) is enabled during ONNX inference.
    pub ai_tta_enabled: bool,
    pub ai_backend: onnx_ai::InferenceBackend,
    /// Optional user-selected local `.onnx` model path when `ai_model_preset == Custom`.
    pub ai_custom_model_path: Option<PathBuf>,
    /// Output logit index representing the AI class for custom local `.onnx` models.
    pub ai_custom_logit_index: usize,
    /// Live runtime/model download state for the AI detection panel.
    #[allow(dead_code)]
    pub ai_model_download_state: AiModelDownloadState,
    /// Current GitHub update check / download / install state.
    pub update_state: UpdateState,
    pub toast: Option<ToastMessage>,
    pub next_toast_id: u64,
}

impl Default for GlobalUiPrefs {
    fn default() -> Self {
        Self {
            theme_mode: ThemeMode::Light,
            theme_progress: 0.0,
            lang: Lang::Zh,
            workspace_mode: WorkspaceMode::Expert,
            expert_inspector_tab: ExpertInspectorTab::Structured,
            active_rail_tab: ToolRailTab::Blocks,
            drawer_open: true,
            expert_details_open: true,
            settings_open: false,
            chunk_editor_modal: None,
            scanline_modal_open: false,
            scanline_selected_row: None,
            similarity_modal_open: false,
            auto_check_updates: true,
            check_prereleases: false,
            default_safety_mode: EditSafetyMode::Guided,
            ai_model_preset: AiModelPreset::DistilledInt8,
            ai_use_cn_mirror: false,
            ai_tta_enabled: true,
            ai_backend: onnx_ai::InferenceBackend::Auto,
            ai_custom_model_path: None,
            ai_custom_logit_index: 0,
            ai_model_download_state: AiModelDownloadState::Idle,
            update_state: UpdateState::Idle,
            toast: None,
            next_toast_id: 1,
        }
    }
}

impl GlobalUiPrefs {
    /// Returns the current interpolated `ThemeColors` for rendering.
    pub fn theme_colors(&self) -> ThemeColors {
        let light = ThemeColors::light();
        let dark = ThemeColors::dark();
        ThemeColors::lerp(&light, &dark, self.theme_progress)
    }

    /// Switches theme mode and snaps or begins transition target.
    pub fn set_theme_mode(&mut self, mode: ThemeMode, immediate: bool) {
        self.theme_mode = mode;
        if immediate {
            self.theme_progress = mode.target_progress();
        }
    }

    /// Toggles between Light and Dark theme mode (leaves `theme_progress` ready to animate or snap).
    pub fn toggle_theme(&mut self, immediate: bool) {
        let next = self.theme_mode.toggle();
        self.set_theme_mode(next, immediate);
    }

    /// Advances `theme_progress` smoothly toward `theme_mode.target_progress()`.
    /// Returns `true` if animation is still in progress.
    pub fn step_theme_transition(&mut self, step: f32) -> bool {
        let target = self.theme_mode.target_progress();
        let diff = target - self.theme_progress;
        if diff.abs() <= step {
            self.theme_progress = target;
            false
        } else {
            self.theme_progress += diff.signum() * step;
            true
        }
    }

    /// Toggles Chinese / English UI language.
    pub fn toggle_lang(&mut self) {
        self.lang = self.lang.toggle();
    }

    /// Hydrates UI preferences from a `PersistedSettings` snapshot, snapping `theme_progress`
    /// cleanly to `0.0` (Light) or `1.0` (Dark).
    pub fn apply_persisted_settings(&mut self, persisted: &PersistedSettings) {
        let mode = match persisted.theme.trim().to_ascii_lowercase().as_str() {
            "dark" => ThemeMode::Dark,
            _ => ThemeMode::Light,
        };
        self.set_theme_mode(mode, true);

        self.lang = match persisted.lang.trim().to_ascii_lowercase().as_str() {
            "en" | "en-us" | "english" => Lang::En,
            _ => Lang::Zh,
        };

        self.default_safety_mode =
            match persisted.safety_mode.trim().to_ascii_lowercase().as_str() {
                "free" | "free_experiment" | "freeexperiment" => EditSafetyMode::FreeExperiment,
                "expert" | "expert_warn" | "expertwarn" => EditSafetyMode::ExpertWarn,
                _ => EditSafetyMode::Guided,
            };

        self.auto_check_updates = persisted.auto_check_updates;
        self.check_prereleases = persisted.check_prereleases;
        self.ai_model_preset = match persisted
            .ai_model_preset
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "frontier_2026_fp16" | "frontier_2026" | "frontier" => AiModelPreset::Frontier2026Fp16,
            "ai_deepfake_real_3class" | "3class" | "deepfake_3class" => {
                AiModelPreset::AiDeepfakeReal3Class
            }
            "smogy_int8" | "smogy" => AiModelPreset::SmogyInt8,
            "deepfake_v2_int8" | "deepfake_v2" | "deepfake" => AiModelPreset::DeepfakeV2Int8,
            "community_forensics_vit" | "community_forensics" | "commfor" => {
                AiModelPreset::CommunityForensicsViT
            }
            "custom_onnx" | "custom" => AiModelPreset::Custom,
            _ => AiModelPreset::DistilledInt8,
        };
        self.ai_use_cn_mirror = persisted.ai_use_cn_mirror;
        self.ai_tta_enabled = persisted.ai_tta_enabled;
        self.ai_backend = persisted.ai_backend;
        self.ai_custom_model_path = persisted
            .ai_custom_model_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        self.ai_custom_logit_index = persisted.ai_custom_logit_index;
    }

    /// Exports current persistable UI preferences into a `PersistedSettings` struct for JSON storage.
    pub fn to_persisted_settings(&self) -> PersistedSettings {
        PersistedSettings {
            theme: match self.theme_mode {
                ThemeMode::Light => "light".to_string(),
                ThemeMode::Dark => "dark".to_string(),
            },
            lang: match self.lang {
                Lang::Zh => "zh".to_string(),
                Lang::En => "en".to_string(),
            },
            safety_mode: match self.default_safety_mode {
                EditSafetyMode::Guided => "guided".to_string(),
                EditSafetyMode::ExpertWarn => "expert_warn".to_string(),
                EditSafetyMode::FreeExperiment => "free".to_string(),
            },
            auto_check_updates: self.auto_check_updates,
            check_prereleases: self.check_prereleases,
            ai_model_preset: match self.ai_model_preset {
                AiModelPreset::Frontier2026Fp16 => "frontier_2026_fp16".to_string(),
                AiModelPreset::AiDeepfakeReal3Class => "ai_deepfake_real_3class".to_string(),
                AiModelPreset::DistilledInt8 => "distilled_int8".to_string(),
                AiModelPreset::SmogyInt8 => "smogy_int8".to_string(),
                AiModelPreset::DeepfakeV2Int8 => "deepfake_v2_int8".to_string(),
                AiModelPreset::CommunityForensicsViT => "community_forensics_vit".to_string(),
                AiModelPreset::Custom => "custom_onnx".to_string(),
            },
            ai_use_cn_mirror: self.ai_use_cn_mirror,
            ai_tta_enabled: self.ai_tta_enabled,
            ai_backend: self.ai_backend,
            ai_custom_model_path: self
                .ai_custom_model_path
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            ai_custom_logit_index: self.ai_custom_logit_index,
        }
    }

    /// Includes the execution backend so changing engines invalidates cached scores.
    #[allow(dead_code)]
    pub fn ai_neural_config_key(&self) -> String {
        let preset_id = match self.ai_model_preset {
            AiModelPreset::Frontier2026Fp16 => "frontier_2026_fp16",
            AiModelPreset::AiDeepfakeReal3Class => "ai_deepfake_real_3class",
            AiModelPreset::DistilledInt8 => "distilled_int8",
            AiModelPreset::SmogyInt8 => "smogy_int8",
            AiModelPreset::DeepfakeV2Int8 => "deepfake_v2_int8",
            AiModelPreset::CommunityForensicsViT => "community_forensics_vit",
            AiModelPreset::Custom => "custom_onnx",
        };
        let custom = self
            .ai_custom_model_path
            .as_ref()
            .map(|p| p.to_string_lossy())
            .unwrap_or_default();
        format!(
            "{preset_id}|{custom}|{}|{}|{}",
            self.ai_custom_logit_index,
            self.ai_tta_enabled,
            self.ai_backend.label()
        )
    }

    pub fn ai_inference_options(&self) -> onnx_ai::InferenceOptions {
        onnx_ai::InferenceOptions {
            backend: self.ai_backend,
            custom_ai_logit_index: self.ai_custom_logit_index,
            tta: self.ai_tta_enabled,
        }
    }

    /// Displays a new floating Bento toast and returns its unique ID.
    pub fn show_toast(&mut self, level: ToastLevel, text: impl Into<String>) -> u64 {
        let id = self.next_toast_id;
        self.next_toast_id = self.next_toast_id.saturating_add(1);
        self.toast = Some(ToastMessage::new(id, level, text));
        id
    }

    /// Dismisses the active toast only if its ID matches `id`.
    pub fn dismiss_toast(&mut self, id: u64) {
        if self.toast.as_ref().is_some_and(|t| t.id == id) {
            self.toast = None;
        }
    }
}

/// Shared application store held as `Entity<AppStore>` and observed by all views
/// (`ui-canvas`, `ui-easy-mode`, `ui-expert-mode`, and `ui-shell`).
pub struct AppStore {
    pub tabs: Vec<DocumentTab>,
    pub active_tab: Option<usize>,
    pub next_tab_id: u64,
    pub prefs: GlobalUiPrefs,
    /// Shows the Built-in Sample Gallery / Welcome overlay when no tabs are open or when toggled.
    pub show_welcome_overlay: bool,
    /// True while a smooth Light <-> Dark theme interpolation timer is running.
    pub theme_animating: bool,
    /// Monotonic sequence bumped when switching Easy <-> Expert so the shell can animate panels.
    pub mode_transition_seq: u64,
    /// Whether the full-width Authenticity Forensics Workbench modal is currently open.
    pub show_authenticity_modal: bool,
    /// Active section tab inside the Authenticity Forensics Workbench modal.
    pub authenticity_modal_tab: AuthenticityModalTab,
    /// Deferred shell-level actions requested by child views and drained by `LovelyPngApp`.
    #[allow(dead_code)]
    pub pending_app_actions: Vec<PendingAppAction>,
}

impl Default for AppStore {
    fn default() -> Self {
        Self::new()
    }
}

impl AppStore {
    pub fn new() -> Self {
        Self {
            tabs: Vec::new(),
            active_tab: None,
            next_tab_id: 1,
            prefs: GlobalUiPrefs::default(),
            show_welcome_overlay: true,
            theme_animating: false,
            mode_transition_seq: 0,
            show_authenticity_modal: false,
            authenticity_modal_tab: AuthenticityModalTab::ChainAndTimeline,
            pending_app_actions: Vec::new(),
        }
    }

    /// Hydrates global UI preferences from `%APPDATA%\LovelyPNG\settings.json`.
    /// Called during interactive app startup so unit tests calling `AppStore::new()` stay deterministic.
    pub fn load_persisted_prefs(&mut self) {
        let persisted = load_persisted_settings();
        self.prefs.apply_persisted_settings(&persisted);
    }

    /// Persists user-configurable preferences to disk, ignoring I/O errors softly on the UI thread.
    pub fn persist_prefs(&self) {
        let persisted = self.prefs.to_persisted_settings();
        let _ = save_persisted_settings(&persisted);
    }

    pub fn active_tab(&self) -> Option<&DocumentTab> {
        self.active_tab.and_then(|idx| self.tabs.get(idx))
    }

    pub fn active_tab_mut(&mut self) -> Option<&mut DocumentTab> {
        self.active_tab.and_then(|idx| self.tabs.get_mut(idx))
    }

    /// Opens an already-parsed `PngDocument` in a new tab, activates it, and closes the welcome overlay.
    pub fn open_document(
        &mut self,
        title: impl Into<String>,
        path: Option<PathBuf>,
        is_sample: bool,
        doc: PngDocument,
    ) -> usize {
        let id = self.next_tab_id;
        self.next_tab_id = self.next_tab_id.saturating_add(1);
        let mut tab = DocumentTab::new(id, title, path, is_sample, doc);
        tab.safety_mode = self.prefs.default_safety_mode;
        let idx = self.tabs.len();
        if let Some(prev_tab) = self.active_tab_mut() {
            prev_tab.clear_live_align();
        }
        self.tabs.push(tab);
        self.active_tab = Some(idx);
        self.show_welcome_overlay = false;
        self.sync_chunk_editor_modal_after_tab_change(true);
        idx
    }

    /// Parses raw PNG bytes via `PngDocument::from_bytes` and opens them in a new tab,
    /// retaining exact `raw_source_bytes` and `file_context` for raw repair and authenticity forensics.
    pub fn open_bytes(
        &mut self,
        title: impl Into<String>,
        path: Option<PathBuf>,
        bytes: &[u8],
    ) -> Result<usize, CoreError> {
        let doc = PngDocument::from_bytes(bytes)?;
        let title_str = title.into();
        let file_ctx = match path.as_deref() {
            Some(p) => file_context_from_path(p, Some(bytes.len() as u64)),
            None => FileContextHint {
                file_name: Some(title_str.clone()),
                file_size: Some(bytes.len() as u64),
                os_created_utc: None,
                os_modified_utc: None,
            },
        };
        let idx = self.open_document(title_str, path, false, doc);
        if let Some(tab) = self.tabs.get_mut(idx) {
            tab.raw_source_bytes = Some(bytes.to_vec());
            tab.file_context = file_ctx;
        }
        Ok(idx)
    }

    /// Reads a local image file from disk, captures OS filesystem metadata (`file_size`,
    /// `os_created_utc`, `os_modified_utc`, exact `file_name` including disguised extensions),
    /// inspects magic bytes, and opens it in a new tab.
    #[allow(dead_code)]
    pub fn open_path(&mut self, path: &Path) -> Result<usize, String> {
        let bytes = std::fs::read(path)
            .map_err(|err| format!("Failed to read `{}`: {err}", path.display()))?;
        let title = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("image.png")
            .to_string();
        let file_ctx = file_context_from_path(path, Some(bytes.len() as u64));
        let idx = self.open_any_image_bytes(title, Some(path.to_path_buf()), &bytes)?;
        if let Some(tab) = self.tabs.get_mut(idx) {
            tab.file_context = file_ctx;
        }
        Ok(idx)
    }

    /// Opens any supported image format (`PNG`, `JPEG`, `WebP`, `BMP`, `GIF`, `TIFF`) in a new tab.
    ///
    /// - PNG inputs delegate directly to [`Self::open_bytes`] (100% existing PNG behavior).
    /// - Non-PNG inputs decode to RGBA8, populate `orig_decode`/`mod_decode` and `orig_img`/`mod_img`,
    ///   preserve `raw_source_bytes`, switch the rail drawer to `ToolRailTab::AiDetect`, and open as
    ///   a generic image tab (`is_png() == false`).
    #[allow(dead_code)]
    pub fn open_any_image_bytes(
        &mut self,
        title: impl Into<String>,
        path: Option<PathBuf>,
        bytes: &[u8],
    ) -> Result<usize, String> {
        let fmt = detect_image_format(bytes, path.as_deref());
        if fmt == ImageSourceFormat::Png {
            return self
                .open_bytes(title, path, bytes)
                .map_err(|err| err.to_string());
        }

        let buf = Self::decode_comparison_image_bytes(bytes)?;
        let ihdr = IhdrInfo {
            width: buf.width,
            height: buf.height,
            bit_depth: 8,
            color_type: ColorType::Rgba,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        let dec = DecodeOutput {
            image: buf.clone(),
            native_samples: None,
            ihdr,
            raw_scanline_filters: Vec::new(),
            palette_indices: None,
            palette_rgb: None,
            trns_raw: None,
            gamma: None,
            bkgd_rgb: None,
            phys: None,
            has_srgb: None,
            has_iccp: None,
            warnings: Vec::new(),
            order_notes: Vec::new(),
            partial_rows: None,
        };
        let img = rgba_to_render_image(&buf);

        let id = self.next_tab_id;
        self.next_tab_id = self.next_tab_id.saturating_add(1);
        let title_str = title.into();
        let file_ctx = match path.as_deref() {
            Some(p) => file_context_from_path(p, Some(bytes.len() as u64)),
            None => FileContextHint {
                file_name: Some(title_str.clone()),
                file_size: Some(bytes.len() as u64),
                os_created_utc: None,
                os_modified_utc: None,
            },
        };
        let mut tab = DocumentTab::new(id, title_str, path, false, PngDocument::new_empty());
        tab.source_format = fmt;
        tab.file_context = file_ctx;
        tab.safety_mode = self.prefs.default_safety_mode;
        tab.raw_source_bytes = Some(bytes.to_vec());
        tab.orig_decode = Some(dec.clone());
        tab.mod_decode = Some(dec);
        tab.orig_img = Some(img.clone());
        tab.mod_img = Some(img);
        tab.cached_render_revision = tab.render_revision;

        if let Some(prev_tab) = self.active_tab_mut() {
            prev_tab.clear_live_align();
        }
        let idx = self.tabs.len();
        self.tabs.push(tab);
        self.active_tab = Some(idx);
        self.show_welcome_overlay = false;
        self.sync_chunk_editor_modal_after_tab_change(true);

        let rail_changed =
            self.prefs.active_rail_tab != ToolRailTab::AiDetect || !self.prefs.drawer_open;
        self.prefs.active_rail_tab = ToolRailTab::AiDetect;
        self.prefs.drawer_open = true;
        if rail_changed {
            self.mode_transition_seq = self.mode_transition_seq.saturating_add(1);
        }
        self.clear_active_live_align_if_not_repair();
        self.clear_active_stego_spotlight_if_not_forensics();

        Ok(idx)
    }

    /// Converts the active non-PNG generic image tab into a new editable lossless PNG tab,
    /// activates it, switches to `ToolRailTab::Blocks`, displays a localized success toast,
    /// and returns the new tab index.
    #[allow(dead_code)]
    pub fn convert_active_tab_to_png(&mut self) -> Result<usize, String> {
        let lang = self.prefs.lang;
        let (source_fmt, orig_title, rgba_buf) = {
            let Some(tab) = self.active_tab() else {
                return Err(tr(
                    lang,
                    "当前没有打开的图像标签页",
                    "No active image tab to convert",
                )
                .to_string());
            };
            if tab.is_png() {
                return Err(tr(
                    lang,
                    "当前标签页已经是 PNG 格式",
                    "The active tab is already a PNG image",
                )
                .to_string());
            }
            let Some(dec) = tab.mod_decode.as_ref() else {
                return Err(tr(
                    lang,
                    "当前图像尚未解码，无法转换为 PNG",
                    "Active image has no decoded pixels to convert to PNG",
                )
                .to_string());
            };
            (tab.source_format, tab.title.clone(), dec.image.clone())
        };

        let png_bytes = encode_rgba_to_png_bytes(&rgba_buf)
            .map_err(|err| format!("Failed to encode lossless PNG: {err}"))?;
        let new_title = title_with_png_extension(&orig_title);
        let new_idx = self
            .open_bytes(new_title.clone(), None, &png_bytes)
            .map_err(|err| err.to_string())?;

        let rail_changed =
            self.prefs.active_rail_tab != ToolRailTab::Blocks || !self.prefs.drawer_open;
        self.prefs.active_rail_tab = ToolRailTab::Blocks;
        self.prefs.drawer_open = true;
        if rail_changed {
            self.mode_transition_seq = self.mode_transition_seq.saturating_add(1);
        }
        self.clear_active_live_align_if_not_repair();
        self.clear_active_stego_spotlight_if_not_forensics();
        self.clear_active_ai_visual_overlay_if_not_ai_detect();

        let toast_msg = match lang {
            Lang::Zh => format!(
                "已将 {} 图像无损转换为 PNG（{}）",
                source_fmt.label(),
                new_title
            ),
            Lang::En => format!(
                "Converted {} image to lossless PNG ({})",
                source_fmt.label(),
                new_title
            ),
        };
        self.prefs.show_toast(ToastLevel::Success, toast_msg);

        Ok(new_idx)
    }

    /// Opens an extracted embedded PNG byte slice in a new document tab.
    pub fn open_extracted_png(
        &mut self,
        title: impl Into<String>,
        bytes: &[u8],
    ) -> Result<usize, CoreError> {
        self.open_bytes(title, None, bytes)
    }

    /// Generates one of the built-in interactive sample PNGs and opens it in a new tab.
    pub fn open_sample(&mut self, sample_id: &str) -> Result<usize, CoreError> {
        let doc = generate_sample_png(sample_id)?;
        let title = list_sample_presets()
            .into_iter()
            .find(|p| p.id == sample_id)
            .map(|p| tr(self.prefs.lang, p.title_zh, p.title_en).to_string())
            .unwrap_or_else(|| format!("{sample_id}.png"));
        Ok(self.open_document(title, None, true, doc))
    }

    /// Closes tab `idx` and immediately frees all of its GPU textures via `window.drop_image(...)`.
    pub fn close_tab(&mut self, idx: usize, window: &mut Window) {
        if idx >= self.tabs.len() {
            return;
        }
        let prev_active_tab_id = self.active_tab().map(|t| t.id);
        let mut removed = self.tabs.remove(idx);
        removed.drain_stale_images(window);
        removed.clear_all_cached_images();
        removed.drain_stale_images(window);

        if self.tabs.is_empty() {
            self.active_tab = None;
            self.show_welcome_overlay = true;
            self.prefs.chunk_editor_modal = None;
            self.prefs.scanline_modal_open = false;
            self.prefs.similarity_modal_open = false;
            self.show_authenticity_modal = false;
            return;
        }

        if let Some(active) = self.active_tab {
            if active == idx {
                self.active_tab = Some(idx.min(self.tabs.len() - 1));
            } else if active > idx {
                self.active_tab = Some(active - 1);
            }
        }

        let new_active_tab_id = self.active_tab().map(|t| t.id);
        self.sync_chunk_editor_modal_after_tab_change(prev_active_tab_id != new_active_tab_id);
    }

    /// Closes `chunk_editor_modal` when switching to a different tab or when its `chunk_id`
    /// no longer exists in the active tab.
    fn sync_chunk_editor_modal_after_tab_change(&mut self, tab_changed: bool) {
        if tab_changed {
            self.prefs.chunk_editor_modal = None;
            return;
        }
        if let Some(modal_chunk_id) = self.prefs.chunk_editor_modal.as_ref().map(|m| m.chunk_id) {
            let still_valid = self
                .active_tab()
                .is_some_and(|t| t.doc.chunk_by_id(modal_chunk_id).is_some());
            if !still_valid {
                self.prefs.chunk_editor_modal = None;
            }
        }
    }

    /// Opens the Dedicated Chunk Editor Modal for `chunk_id` on `tab`, closing any competing
    /// modal (`settings_open`, `scanline_modal_open`, `similarity_modal_open`) and selecting
    /// `chunk_id` on the active tab.
    #[allow(dead_code)]
    pub fn open_chunk_editor_modal(&mut self, chunk_id: ChunkId, tab: ChunkEditorModalTab) {
        let exists = self
            .active_tab()
            .is_some_and(|t| t.doc.chunk_by_id(chunk_id).is_some());
        if !exists {
            return;
        }
        self.prefs.settings_open = false;
        self.prefs.scanline_modal_open = false;
        self.prefs.similarity_modal_open = false;
        self.show_authenticity_modal = false;
        self.show_welcome_overlay = false;
        if let Some(active) = self.active_tab_mut() {
            active.selected_chunk_id = Some(chunk_id);
        }
        self.prefs.chunk_editor_modal = Some(ChunkEditorModalState {
            chunk_id,
            tab,
            hex_page_offset: 0,
            hex_search_query: String::new(),
        });
    }

    /// Resolves `chunk_index` in the active tab and opens the Dedicated Chunk Editor Modal
    /// directly on `ChunkEditorModalTab::Hex` at the 512-byte (16-byte aligned) page containing
    /// `byte_offset_in_chunk`.
    #[allow(dead_code)]
    pub fn open_chunk_hex_at(&mut self, chunk_index: usize, byte_offset_in_chunk: usize) {
        let Some(chunk_id) = self
            .active_tab()
            .and_then(|t| t.doc.chunks.get(chunk_index))
            .map(|c| c.id)
        else {
            return;
        };
        let page_offset = (byte_offset_in_chunk / 512) * 512;
        self.prefs.settings_open = false;
        self.prefs.scanline_modal_open = false;
        self.prefs.similarity_modal_open = false;
        self.show_authenticity_modal = false;
        self.show_welcome_overlay = false;
        if let Some(active) = self.active_tab_mut() {
            active.selected_chunk_id = Some(chunk_id);
        }
        self.prefs.chunk_editor_modal = Some(ChunkEditorModalState {
            chunk_id,
            tab: ChunkEditorModalTab::Hex,
            hex_page_offset: page_offset,
            hex_search_query: String::new(),
        });
    }

    /// Steps the Dedicated Chunk Editor Modal to the previous or next chunk in the active tab,
    /// keeping the modal open, syncing `selected_chunk_id`, and resetting `hex_page_offset = 0`.
    #[allow(dead_code)]
    pub fn step_chunk_editor_modal(&mut self, delta: isize) {
        let Some(current_id) = self.prefs.chunk_editor_modal.as_ref().map(|m| m.chunk_id) else {
            return;
        };
        let next_id = {
            let Some(tab) = self.active_tab() else {
                self.prefs.chunk_editor_modal = None;
                return;
            };
            let len = tab.doc.chunks.len();
            if len == 0 {
                self.prefs.chunk_editor_modal = None;
                return;
            }
            let cur_idx = tab
                .doc
                .chunks
                .iter()
                .position(|c| c.id == current_id)
                .unwrap_or(0);
            let next_idx = (cur_idx as isize + delta).clamp(0, (len - 1) as isize) as usize;
            tab.doc.chunks[next_idx].id
        };
        if let Some(tab) = self.active_tab_mut() {
            tab.selected_chunk_id = Some(next_id);
        }
        if let Some(modal) = self.prefs.chunk_editor_modal.as_mut() {
            modal.chunk_id = next_id;
            modal.hex_page_offset = 0;
        }
    }

    /// Closes the Dedicated Chunk Editor Modal.
    #[allow(dead_code)]
    pub fn close_chunk_editor_modal(&mut self) {
        self.prefs.chunk_editor_modal = None;
    }

    /// Opens the Scanline Filter Workbench modal, closing any competing modal
    /// (`settings_open`, `chunk_editor_modal`, `similarity_modal_open`, `show_authenticity_modal`).
    #[allow(dead_code)]
    pub fn open_scanline_modal(&mut self) {
        self.prefs.settings_open = false;
        self.prefs.chunk_editor_modal = None;
        self.prefs.similarity_modal_open = false;
        self.show_authenticity_modal = false;
        self.prefs.scanline_modal_open = true;
    }

    /// Closes the Scanline Filter Workbench modal.
    #[allow(dead_code)]
    pub fn close_scanline_modal(&mut self) {
        self.prefs.scanline_modal_open = false;
    }

    /// Opens the Image Similarity Comparison modal, closing any competing modal
    /// (`settings_open`, `chunk_editor_modal`, `scanline_modal_open`, `show_authenticity_modal`).
    #[allow(dead_code)]
    pub fn open_similarity_modal(&mut self) {
        self.prefs.settings_open = false;
        self.prefs.chunk_editor_modal = None;
        self.prefs.scanline_modal_open = false;
        self.show_authenticity_modal = false;
        self.prefs.similarity_modal_open = true;
    }

    /// Closes the Image Similarity Comparison modal.
    #[allow(dead_code)]
    pub fn close_similarity_modal(&mut self) {
        self.prefs.similarity_modal_open = false;
    }

    /// Opens the wide Authenticity Forensics Workbench modal on `tab`, closing any competing modal
    /// and lazily ensuring the active tab's 8-pillar authenticity report is populated.
    #[allow(dead_code)]
    pub fn open_authenticity_modal(&mut self, tab: AuthenticityModalTab) {
        self.prefs.settings_open = false;
        self.prefs.chunk_editor_modal = None;
        self.prefs.scanline_modal_open = false;
        self.prefs.similarity_modal_open = false;
        self.show_welcome_overlay = false;
        self.authenticity_modal_tab = tab;
        self.show_authenticity_modal = true;
        if tab != AuthenticityModalTab::Batch {
            let _ = self.ensure_authenticity_report();
        }
    }

    /// Closes the wide Authenticity Forensics Workbench modal.
    #[allow(dead_code)]
    pub fn close_authenticity_modal(&mut self) {
        self.show_authenticity_modal = false;
    }

    /// Queues a deferred shell-level action (`ExportAuthenticityHtml`, `ExportAuthenticityJson`,
    /// `RunAuthenticityOnnxInference`, etc.) for `LovelyPngApp` to execute outside view render.
    #[allow(dead_code)]
    pub fn request_app_action(&mut self, action: PendingAppAction) {
        if self.pending_app_actions.last() != Some(&action) {
            self.pending_app_actions.push(action);
        }
    }

    /// Drains all queued deferred shell-level actions.
    #[allow(dead_code)]
    pub fn take_pending_app_actions(&mut self) -> Vec<PendingAppAction> {
        std::mem::take(&mut self.pending_app_actions)
    }

    /// Lazily runs the unified 8-pillar authenticity forensics pipeline on the active tab when
    /// missing or stale, caches the result on `DocumentTab::authenticity_cache`, and keeps
    /// `DocumentTab::ai_detect_cache` cleanly synchronized from `report.ai_report`.
    #[allow(dead_code)]
    pub fn ensure_authenticity_report(&mut self) -> Option<&AuthenticityReport> {
        let active_idx = self.active_tab?;
        let current_neural_key = self.prefs.ai_neural_config_key();

        let needs_compute = {
            let tab = self.tabs.get(active_idx)?;
            let has_decoded = tab.mod_decode.is_some();
            !tab.authenticity_cache.as_ref().is_some_and(|c| {
                c.revision == tab.content_revision && (!has_decoded || c.has_decoded_image)
            })
        };

        if needs_compute {
            let tab = self.tabs.get_mut(active_idx)?;
            let tab_rev = tab.content_revision;
            let doc_fp = compute_tab_content_fingerprint(tab);
            let ela_q = tab.ela_quality.clamp(50, 98);
            let ela_s = if tab.ela_scale.is_finite() {
                tab.ela_scale.clamp(1.0, 40.0)
            } else {
                DEFAULT_ELA_SCALE
            };
            tab.ela_quality = ela_q;
            tab.ela_scale = ela_s;

            let mut file_ctx = tab.file_context.clone();
            if file_ctx.file_name.is_none() {
                file_ctx.file_name = Some(tab.title.clone());
            }

            // A cached ensemble includes region matches and disagreement. Reusing
            // its aggregate as a standalone classifier would lose those decisions.
            let reusable_ensemble = tab.authenticity_cache.as_ref()
                .filter(|c| c.doc_fingerprint == doc_fp && c.neural_config_key == current_neural_key)
                .and_then(|c| c.report.neural_ensemble.clone());
            let reusable_neural = tab
                .ai_detect_cache
                .as_ref()
                .filter(|c| {
                    c.doc_fingerprint == doc_fp
                        && c.neural_config_key.as_deref() == Some(current_neural_key.as_str())
                })
                .and_then(|c| c.report.neural_result.clone())
                .filter(|n| n.model_id != "neural_ensemble");
            let prev_details_expanded = tab
                .ai_detect_cache
                .as_ref()
                .is_some_and(|c| c.details_expanded);
            let prev_strip_stealth = tab
                .ai_detect_cache
                .as_ref()
                .is_some_and(|c| c.strip_stealth_alpha);

            let has_decoded = tab.mod_decode.is_some();
            let mut report = if tab.is_png() {
                let serialized;
                let raw_bytes: &[u8] = if !tab.dirty {
                    if let Some(raw) = tab.raw_source_bytes.as_deref() {
                        raw
                    } else {
                        serialized = tab.doc.to_bytes();
                        &serialized
                    }
                } else {
                    serialized = tab.doc.to_bytes();
                    &serialized
                };
                let decoded_ref = tab.mod_decode.as_ref().map(|d| &d.image);
                analyze_authenticity_png(&tab.doc, raw_bytes, decoded_ref, file_ctx, ela_q, ela_s)
            } else {
                let decoded_ref = tab.mod_decode.as_ref().map(|d| &d.image)?;
                let raw_bytes = tab.raw_source_bytes.as_deref().unwrap_or(&[]);
                analyze_authenticity_generic(
                    raw_bytes,
                    decoded_ref,
                    tab.source_format,
                    file_ctx,
                    ela_q,
                    ela_s,
                )
            };

            let mut applied_neural_key = String::new();
            if let Some(ensemble) = reusable_ensemble {
                fuse_authenticity_ensemble(&mut report, ensemble);
                applied_neural_key = current_neural_key;
            } else if let Some(nr) = reusable_neural {
                fuse_authenticity_neural(&mut report, nr);
                applied_neural_key = current_neural_key;
            }

            let mut ai_cache = AiDetectTabCache::new(
                doc_fp,
                has_decoded || report.image_width > 0,
                report.ai_report.clone(),
                prev_details_expanded,
                prev_strip_stealth,
            );
            if !applied_neural_key.is_empty() {
                ai_cache.neural_config_key = Some(applied_neural_key.clone());
            }
            tab.ai_detect_cache = Some(ai_cache);

            tab.authenticity_cache = Some(AuthenticityTabCache {
                revision: tab_rev,
                doc_fingerprint: doc_fp,
                has_decoded_image: has_decoded || report.image_width > 0,
                neural_config_key: applied_neural_key,
                neural_running: false,
                neural_error: None,
                ensemble_running: false,
                ensemble_progress_text: None,
                ensemble_error: None,
                ela_quality: ela_q,
                ela_scale: ela_s,
                report,
                cached_ela_rgba: None,
                cached_block_grid_rgba: None,
                cached_copy_move_rgba: None,
                cached_neural_local_rgba: None,
            });
        }

        self.tabs
            .get(active_idx)
            .and_then(|t| t.authenticity_cache.as_ref())
            .map(|c| &c.report)
    }

    /// Forces a fresh 8-pillar authenticity analysis on the active tab and clears stale overlay caches.
    #[allow(dead_code)]
    pub fn recompute_authenticity_report(&mut self) {
        if let Some(tab) = self.active_tab_mut() {
            tab.authenticity_cache = None;
            tab.ai_detect_cache = None;
            tab.mark_dirty_render();
        }
        let _ = self.ensure_authenticity_report();
    }

    /// Sets the active tab's forensic canvas overlay (`Ela`, `BlockGrid`, `CopyMove`,
    /// `PatchHeatmap`, `NoiseResidual`, `FftSpectrum`, or `None`), lazily populating cached
    /// tamper overlay RGBA buffers and keeping `overlay_mode` cleanly synchronized.
    #[allow(dead_code)]
    pub fn set_forensic_overlay(&mut self, mode: ForensicCanvasOverlay) {
        if mode.is_active() {
            let _ = self.ensure_authenticity_report();
        }
        let Some(active_idx) = self.active_tab else {
            return;
        };
        let decoded_opt = {
            let Some(tab) = self.tabs.get(active_idx) else {
                return;
            };
            tab.mod_decode.as_ref().map(|d| d.image.clone()).or_else(|| {
                tab.is_png()
                    .then(|| {
                        decode_document(&tab.doc, &tab.preview_options)
                            .ok()
                            .map(|d| d.image)
                    })
                    .flatten()
            })
        };

        let Some(tab) = self.tabs.get_mut(active_idx) else {
            return;
        };
        tab.forensic_overlay = mode;
        match mode {
            ForensicCanvasOverlay::None => {
                if matches!(tab.overlay_mode, CanvasOverlayMode::AiVisual(_)) {
                    tab.overlay_mode = CanvasOverlayMode::Normal;
                }
            }
            ForensicCanvasOverlay::PatchHeatmap
            | ForensicCanvasOverlay::NoiseResidual
            | ForensicCanvasOverlay::FftSpectrum => {
                tab.clear_stego_spotlight();
                if let Some(ai_mode) = mode.to_ai_visual_mode() {
                    tab.overlay_mode = CanvasOverlayMode::AiVisual(ai_mode);
                }
                if matches!(
                    tab.compare_mode,
                    CompareMode::DiffHeatmap | CompareMode::HoldOriginal
                ) {
                    tab.compare_mode = CompareMode::SingleModified;
                }
            }
            ForensicCanvasOverlay::NeuralLocal
            | ForensicCanvasOverlay::Ela
            | ForensicCanvasOverlay::BlockGrid
            | ForensicCanvasOverlay::CopyMove => {
                tab.clear_stego_spotlight();
                if matches!(tab.overlay_mode, CanvasOverlayMode::AiVisual(_)) {
                    tab.overlay_mode = CanvasOverlayMode::Normal;
                }
                if matches!(
                    tab.compare_mode,
                    CompareMode::DiffHeatmap | CompareMode::HoldOriginal
                ) {
                    tab.compare_mode = CompareMode::SingleModified;
                }
                if let (Some(decoded), Some(cache)) =
                    (decoded_opt.as_ref(), tab.authenticity_cache.as_mut())
                {
                    match mode {
                        ForensicCanvasOverlay::NeuralLocal => {
                            if cache.cached_neural_local_rgba.is_none() {
                                if let Some(ensemble) = cache.report.neural_ensemble.as_ref() {
                                    cache.cached_neural_local_rgba =
                                        Some(render_neural_local_overlay(decoded, ensemble));
                                }
                            }
                        }
                        ForensicCanvasOverlay::Ela => {
                            let stale = cache.cached_ela_rgba.is_none()
                                || cache.ela_quality != tab.ela_quality
                                || (cache.ela_scale - tab.ela_scale).abs() > 0.01;
                            if stale {
                                cache.cached_ela_rgba = Some(render_ela_overlay(
                                    decoded,
                                    tab.ela_quality,
                                    tab.ela_scale,
                                ));
                                cache.ela_quality = tab.ela_quality;
                                cache.ela_scale = tab.ela_scale;
                            }
                        }
                        ForensicCanvasOverlay::BlockGrid => {
                            if cache.cached_block_grid_rgba.is_none() {
                                cache.cached_block_grid_rgba = Some(render_block_grid_overlay(
                                    decoded,
                                    &cache.report.block_grid,
                                ));
                            }
                        }
                        ForensicCanvasOverlay::CopyMove => {
                            if cache.cached_copy_move_rgba.is_none() {
                                cache.cached_copy_move_rgba = Some(render_copy_move_overlay(
                                    decoded,
                                    &cache.report.copy_move,
                                ));
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        tab.mark_dirty_render();
    }

    /// Toggles `mode` on the active tab: clicking an already-active forensic overlay restores `None`.
    #[allow(dead_code)]
    pub fn toggle_forensic_overlay(&mut self, mode: ForensicCanvasOverlay) {
        let is_same = self
            .active_tab()
            .is_some_and(|tab| tab.forensic_overlay == mode);
        if is_same {
            self.set_forensic_overlay(ForensicCanvasOverlay::None);
        } else {
            self.set_forensic_overlay(mode);
        }
    }

    /// Updates the active tab's ELA quality (`50..=98`) and scale (`1.0..=40.0`), refreshes the
    /// ELA statistics and derived contradictions via `refresh_authenticity_ela`, and re-renders
    /// `cached_ela_rgba`.
    #[allow(dead_code)]
    pub fn set_ela_params(&mut self, quality: u8, scale: f32) {
        let clamped_q = quality.clamp(50, 98);
        let clamped_s = if scale.is_finite() {
            scale.clamp(1.0, 40.0)
        } else {
            DEFAULT_ELA_SCALE
        };

        let Some(active_idx) = self.active_tab else {
            return;
        };
        if let Some(tab) = self.tabs.get_mut(active_idx) {
            tab.ela_quality = clamped_q;
            tab.ela_scale = clamped_s;
        }

        let _ = self.ensure_authenticity_report();

        let decoded_opt = {
            let Some(tab) = self.tabs.get(active_idx) else {
                return;
            };
            tab.mod_decode.as_ref().map(|d| d.image.clone()).or_else(|| {
                tab.is_png()
                    .then(|| {
                        decode_document(&tab.doc, &tab.preview_options)
                            .ok()
                            .map(|d| d.image)
                    })
                    .flatten()
            })
        };

        if let Some(tab) = self.tabs.get_mut(active_idx) {
            if let (Some(decoded), Some(cache)) =
                (decoded_opt.as_ref(), tab.authenticity_cache.as_mut())
            {
                refresh_authenticity_ela(&mut cache.report, decoded, clamped_q, clamped_s);
                cache.ela_quality = clamped_q;
                cache.ela_scale = clamped_s;
                cache.cached_ela_rgba = Some(render_ela_overlay(decoded, clamped_q, clamped_s));
                if let Some(ai_cache) = tab.ai_detect_cache.as_mut() {
                    ai_cache.report = cache.report.ai_report.clone();
                }
            }
            tab.mark_dirty_render();
        }
    }

    /// Returns the rendered RGBA buffer for the active tab's `ForensicCanvasOverlay`
    /// (`Ela`, `BlockGrid`, `CopyMove`, `PatchHeatmap`, `NoiseResidual`, `FftSpectrum`),
    /// lazily computing and caching tamper overlays as needed.
    #[allow(dead_code)]
    pub fn active_forensic_overlay_rgba(&mut self) -> Option<RgbaImageBuffer> {
        let active_idx = self.active_tab?;
        let mode = self.tabs.get(active_idx)?.forensic_overlay;
        if !mode.is_active() {
            return None;
        }

        let _ = self.ensure_authenticity_report()?;

        let decoded = {
            let tab = self.tabs.get(active_idx)?;
            tab.mod_decode.as_ref().map(|d| d.image.clone()).or_else(|| {
                tab.is_png()
                    .then(|| {
                        decode_document(&tab.doc, &tab.preview_options)
                            .ok()
                            .map(|d| d.image)
                    })
                    .flatten()
            })
        }?;

        let tab = self.tabs.get_mut(active_idx)?;
        let cache = tab.authenticity_cache.as_mut()?;

        match mode {
            ForensicCanvasOverlay::None => None,
            ForensicCanvasOverlay::NeuralLocal => {
                let ensemble = cache.report.neural_ensemble.as_ref()?;
                if cache.cached_neural_local_rgba.is_none() {
                    cache.cached_neural_local_rgba =
                        Some(render_neural_local_overlay(&decoded, ensemble));
                }
                cache.cached_neural_local_rgba.clone()
            }
            ForensicCanvasOverlay::Ela => {
                let stale = cache.cached_ela_rgba.is_none()
                    || cache.ela_quality != tab.ela_quality
                    || (cache.ela_scale - tab.ela_scale).abs() > 0.01;
                if stale {
                    cache.cached_ela_rgba =
                        Some(render_ela_overlay(&decoded, tab.ela_quality, tab.ela_scale));
                    cache.ela_quality = tab.ela_quality;
                    cache.ela_scale = tab.ela_scale;
                }
                cache.cached_ela_rgba.clone()
            }
            ForensicCanvasOverlay::BlockGrid => {
                if cache.cached_block_grid_rgba.is_none() {
                    cache.cached_block_grid_rgba =
                        Some(render_block_grid_overlay(&decoded, &cache.report.block_grid));
                }
                cache.cached_block_grid_rgba.clone()
            }
            ForensicCanvasOverlay::CopyMove => {
                if cache.cached_copy_move_rgba.is_none() {
                    cache.cached_copy_move_rgba =
                        Some(render_copy_move_overlay(&decoded, &cache.report.copy_move));
                }
                cache.cached_copy_move_rgba.clone()
            }
            ForensicCanvasOverlay::PatchHeatmap => Some(render_ai_visual_overlay(
                &decoded,
                &cache.report.ai_report,
                AiCanvasVisualMode::PatchHeatmap,
            )),
            ForensicCanvasOverlay::NoiseResidual => Some(render_ai_visual_overlay(
                &decoded,
                &cache.report.ai_report,
                AiCanvasVisualMode::NoiseResidual,
            )),
            ForensicCanvasOverlay::FftSpectrum => Some(render_ai_visual_overlay(
                &decoded,
                &cache.report.ai_report,
                AiCanvasVisualMode::FftSpectrum,
            )),
        }
    }

    /// Fuses a completed background ONNX `NeuralModelResult` into the matching tab's
    /// `authenticity_cache` (via `fuse_authenticity_neural`) AND keeps `ai_detect_cache` in sync.
    #[allow(dead_code)]
    pub fn apply_authenticity_neural_result(
        &mut self,
        tab_id: u64,
        revision: u64,
        config_key: String,
        neural: NeuralModelResult,
    ) {
        let Some(tab) = self.tabs.iter_mut().find(|t| t.id == tab_id) else {
            return;
        };
        if let Some(cache) = tab.authenticity_cache.as_mut() {
            if cache.revision == revision {
                fuse_authenticity_neural(&mut cache.report, neural.clone());
                cache.cached_neural_local_rgba = None;
                cache.neural_config_key = config_key.clone();
                cache.neural_running = false;
                cache.neural_error = None;

                let synced_ai_report = cache.report.ai_report.clone();
                let doc_fp = cache.doc_fingerprint;
                let has_decoded = cache.has_decoded_image;
                if let Some(ai_cache) = tab.ai_detect_cache.as_mut() {
                    ai_cache.report = synced_ai_report;
                    ai_cache.neural_config_key = Some(config_key);
                    ai_cache.neural_running = false;
                    ai_cache.neural_error = None;
                } else {
                    let mut ai_cache =
                        AiDetectTabCache::new(doc_fp, has_decoded, synced_ai_report, false, false);
                    ai_cache.neural_config_key = Some(config_key);
                    tab.ai_detect_cache = Some(ai_cache);
                }
                return;
            }
        }

        if tab.content_revision == revision {
            if let Some(ai_cache) = tab.ai_detect_cache.as_mut() {
                fuse_neural_result(&mut ai_cache.report, neural);
                ai_cache.neural_config_key = Some(config_key);
                ai_cache.neural_running = false;
                ai_cache.neural_error = None;
            }
        }
    }

    /// Records a background ONNX inference error on the matching tab's `authenticity_cache` and
    /// `ai_detect_cache` so the UI clears its running spinner cleanly.
    #[allow(dead_code)]
    pub fn apply_authenticity_neural_error(
        &mut self,
        tab_id: u64,
        revision: u64,
        config_key: String,
        error: String,
    ) {
        let Some(tab) = self.tabs.iter_mut().find(|t| t.id == tab_id) else {
            return;
        };
        if let Some(cache) = tab.authenticity_cache.as_mut() {
            if cache.revision == revision {
                cache.neural_running = false;
                cache.neural_config_key = config_key.clone();
                cache.neural_error = Some(error.clone());
            }
        }
        if tab.content_revision == revision {
            if let Some(ai_cache) = tab.ai_detect_cache.as_mut() {
                ai_cache.neural_running = false;
                ai_cache.neural_config_key = Some(config_key);
                ai_cache.neural_error = Some(error);
            }
        }
    }

    /// Fuses a completed multi-model `NeuralEnsembleReport` into the matching tab's
    /// `authenticity_cache` (via `fuse_authenticity_ensemble`), clears stale neural overlay
    /// cache and ensemble progress/error fields, and synchronizes `ai_detect_cache`.
    #[allow(dead_code)]
    pub fn apply_authenticity_ensemble_result(
        &mut self,
        tab_id: u64,
        revision: u64,
        ensemble: NeuralEnsembleReport,
    ) {
        let current_key = self.prefs.ai_neural_config_key();
        let Some(tab) = self.tabs.iter_mut().find(|t| t.id == tab_id) else {
            return;
        };
        if let Some(cache) = tab.authenticity_cache.as_mut() {
            if cache.revision == revision {
                fuse_authenticity_ensemble(&mut cache.report, ensemble);
                cache.cached_neural_local_rgba = None;
                cache.ensemble_running = false;
                cache.ensemble_progress_text = None;
                cache.ensemble_error = None;
                cache.neural_running = false;
                cache.neural_error = None;
                cache.neural_config_key = current_key.clone();

                let synced_ai_report = cache.report.ai_report.clone();
                let doc_fp = cache.doc_fingerprint;
                let has_decoded = cache.has_decoded_image;
                if let Some(ai_cache) = tab.ai_detect_cache.as_mut() {
                    ai_cache.report = synced_ai_report;
                    ai_cache.neural_config_key = Some(current_key);
                    ai_cache.neural_running = false;
                    ai_cache.neural_error = None;
                } else {
                    let mut ai_cache =
                        AiDetectTabCache::new(doc_fp, has_decoded, synced_ai_report, false, false);
                    ai_cache.neural_config_key = Some(current_key);
                    tab.ai_detect_cache = Some(ai_cache);
                }
                tab.mark_dirty_render();
            }
        }
    }

    /// Records a background multi-model ensemble inference error on the matching tab's
    /// `authenticity_cache` so the UI clears its running indicator cleanly.
    #[allow(dead_code)]
    pub fn apply_authenticity_ensemble_error(
        &mut self,
        tab_id: u64,
        revision: u64,
        error: String,
    ) {
        let Some(tab) = self.tabs.iter_mut().find(|t| t.id == tab_id) else {
            return;
        };
        if let Some(cache) = tab.authenticity_cache.as_mut() {
            if cache.revision == revision {
                cache.ensemble_running = false;
                cache.ensemble_progress_text = None;
                cache.ensemble_error = Some(error);
            }
        }
    }

    /// Updates live progress text for an in-flight multi-model ensemble scan on the matching tab.
    #[allow(dead_code)]
    pub fn set_authenticity_ensemble_progress(&mut self, tab_id: u64, text: Option<String>) {
        let Some(tab) = self.tabs.iter_mut().find(|t| t.id == tab_id) else {
            return;
        };
        if let Some(cache) = tab.authenticity_cache.as_mut() {
            cache.ensemble_progress_text = text;
        }
    }

    /// Maximum pixel count permitted when decoding external comparison images (64M pixels).
    const MAX_COMPARISON_IMAGE_PIXELS: u64 = 64_000_000;

    /// Decodes an external comparison image from raw bytes into an RGBA8 [`RgbaImageBuffer`].
    ///
    /// Uses `lovely-png-core` (`PngDocument::from_bytes` + `decode_document`) first whenever the
    /// PNG signature matches, then falls back cleanly to `image::load_from_memory` for PNG/JPEG/
    /// WebP/BMP/GIF/etc., enforcing a 64M-pixel sanity cap.
    #[allow(dead_code)]
    pub fn decode_comparison_image_bytes(bytes: &[u8]) -> Result<RgbaImageBuffer, String> {
        const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

        if bytes.is_empty() {
            return Err("Image data is empty".to_string());
        }

        let check_dims = |w: u32, h: u32| -> Result<(), String> {
            if w == 0 || h == 0 {
                return Err(format!("Invalid image dimensions: {w}×{h}"));
            }
            let pixels = (w as u64).saturating_mul(h as u64);
            if pixels > Self::MAX_COMPARISON_IMAGE_PIXELS {
                return Err(format!(
                    "Image dimensions {w}×{h} ({pixels} px) exceed the 64M-pixel safety limit"
                ));
            }
            Ok(())
        };

        if bytes.starts_with(&PNG_SIGNATURE) {
            if let Ok(doc) = PngDocument::from_bytes(bytes) {
                if let Some(ihdr) = doc.parse_ihdr() {
                    check_dims(ihdr.width, ihdr.height)?;
                }
                if let Ok(decoded) = decode_document(&doc, &PreviewOptions::default()) {
                    check_dims(decoded.image.width, decoded.image.height)?;
                    return Ok(decoded.image);
                }
            }
        }

        if let Ok(reader) =
            image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format()
        {
            if let Ok((w, h)) = reader.into_dimensions() {
                check_dims(w, h)?;
            }
        }

        let dyn_img = image::load_from_memory(bytes)
            .map_err(|e| format!("Failed to decode comparison image: {e}"))?;
        let rgba = dyn_img.to_rgba8();
        let (w, h) = rgba.dimensions();
        check_dims(w, h)?;
        Ok(RgbaImageBuffer {
            width: w,
            height: h,
            pixels: rgba.into_raw(),
        })
    }

    /// Applies an external comparison image and its computed similarity summary onto the active
    /// tab's canvas, switches to `mode`, resets conflicting canvas overlays when entering
    /// `CompareMode::DiffHeatmap`, closes the similarity modal, and bumps `render_revision`.
    #[allow(dead_code)]
    pub fn apply_compare_external_to_canvas(
        &mut self,
        name_b: String,
        buf: RgbaImageBuffer,
        summary: CompareSimilaritySummary,
        mode: CompareMode,
    ) {
        self.prefs.similarity_modal_open = false;
        self.show_authenticity_modal = false;
        if let Some(tab) = self.active_tab_mut() {
            tab.clear_stego_spotlight();
            tab.set_compare_external_rgba(name_b, buf);
            tab.compare_similarity_summary = Some(summary);
            tab.compare_mode = mode;
            tab.hold_original = false;
            if mode == CompareMode::DiffHeatmap && tab.overlay_mode != CanvasOverlayMode::Normal {
                tab.overlay_mode = CanvasOverlayMode::Normal;
            }
            tab.mark_dirty_render();
        }
    }

    /// Clears `live_align` on the active tab whenever the Repair drawer is not open and active.
    fn clear_active_live_align_if_not_repair(&mut self) {
        if !self.prefs.drawer_open || self.prefs.active_rail_tab != ToolRailTab::Repair {
            if let Some(tab) = self.active_tab_mut() {
                tab.clear_live_align();
            }
        }
    }

    /// Clears `live_align` on the active tab unconditionally.
    #[allow(dead_code)]
    pub fn clear_active_live_align(&mut self) {
        if let Some(tab) = self.active_tab_mut() {
            tab.clear_live_align();
        }
    }

    /// Clears `stego_spotlight` on the active tab whenever the Forensics drawer is not open and active.
    fn clear_active_stego_spotlight_if_not_forensics(&mut self) {
        if !self.prefs.drawer_open || self.prefs.active_rail_tab != ToolRailTab::Forensics {
            if let Some(tab) = self.active_tab_mut() {
                tab.clear_stego_spotlight();
            }
        }
    }

    /// Clears `stego_spotlight` on the active tab unconditionally.
    #[allow(dead_code)]
    pub fn clear_active_stego_spotlight(&mut self) {
        if let Some(tab) = self.active_tab_mut() {
            tab.clear_stego_spotlight();
        }
    }

    /// Resets `CanvasOverlayMode::AiVisual(_)` on the active tab whenever the AI Detect drawer
    /// is not open and active (preserving `ai_detect_cache`).
    fn clear_active_ai_visual_overlay_if_not_ai_detect(&mut self) {
        if !self.prefs.drawer_open || self.prefs.active_rail_tab != ToolRailTab::AiDetect {
            if let Some(tab) = self.active_tab_mut() {
                tab.clear_ai_visual_overlay();
            }
        }
    }

    /// Activates tab `idx` if valid and hides the welcome overlay, preserving each tab's
    /// own `deep_search_cache` and `stego_spotlight`.
    pub fn select_tab(&mut self, idx: usize) {
        if idx < self.tabs.len() {
            let tab_changed = self.active_tab != Some(idx);
            if tab_changed {
                if let Some(prev_tab) = self.active_tab_mut() {
                    prev_tab.clear_live_align();
                }
                self.tabs[idx].clear_live_align();
            }
            self.active_tab = Some(idx);
            self.show_welcome_overlay = false;
            self.sync_chunk_editor_modal_after_tab_change(tab_changed);
        }
    }

    /// Selects a V2 Icon Rail tab; re-clicking the active open tab collapses the drawer for a ~96% canvas stage.
    #[allow(dead_code)]
    pub fn select_rail_tab(&mut self, tab: ToolRailTab) {
        if self.prefs.drawer_open
            && self.prefs.active_rail_tab == tab
            && !self.show_welcome_overlay
        {
            self.prefs.drawer_open = false;
        } else {
            self.prefs.active_rail_tab = tab;
            self.prefs.drawer_open = true;
            self.show_welcome_overlay = false;
            self.mode_transition_seq = self.mode_transition_seq.saturating_add(1);
        }
        self.clear_active_live_align_if_not_repair();
        self.clear_active_stego_spotlight_if_not_forensics();
        self.clear_active_ai_visual_overlay_if_not_ai_detect();
    }

    /// Opens a V2 Icon Rail tab and ensures the drawer stays open (never toggles closed on repeat click).
    #[allow(dead_code)]
    pub fn open_rail_tab(&mut self, tab: ToolRailTab) {
        let changed = self.prefs.active_rail_tab != tab
            || !self.prefs.drawer_open
            || self.show_welcome_overlay;
        self.prefs.active_rail_tab = tab;
        self.prefs.drawer_open = true;
        self.show_welcome_overlay = false;
        if changed {
            self.mode_transition_seq = self.mode_transition_seq.saturating_add(1);
        }
        self.clear_active_live_align_if_not_repair();
        self.clear_active_stego_spotlight_if_not_forensics();
        self.clear_active_ai_visual_overlay_if_not_ai_detect();
    }

    /// Explicitly expands or collapses the V2 single-focus side drawer.
    #[allow(dead_code)]
    pub fn set_drawer_open(&mut self, open: bool) {
        let changed = self.prefs.drawer_open != open;
        self.prefs.drawer_open = open;
        if changed && open {
            self.mode_transition_seq = self.mode_transition_seq.saturating_add(1);
        }
        self.clear_active_live_align_if_not_repair();
        self.clear_active_stego_spotlight_if_not_forensics();
        self.clear_active_ai_visual_overlay_if_not_ai_detect();
    }

    /// Writes `(width, height)` into the active tab's `IHDR` chunk using
    /// `CandidateSource::ManualOverride`, refreshes the `IHDR` CRC-32, pushes an undo step,
    /// clears `live_align`, resets view & comparison mode when dimensions change, and displays
    /// a localized toast. Returns `true` on success.
    #[allow(dead_code)]
    pub fn commit_manual_dimensions(&mut self, width: u32, height: u32) -> bool {
        let lang = self.prefs.lang;
        let clamped_w = width.clamp(1, LIVE_ALIGN_MAX_DIM);
        let clamped_h = height.clamp(1, LIVE_ALIGN_MAX_DIM);

        let Some(tab) = self.active_tab_mut() else {
            return false;
        };

        let old_dims = parse_ihdr_ci(&tab.doc).map(|ih| (ih.width, ih.height));
        let (color_type, bit_depth) = parse_ihdr_color_format(&tab.doc);
        let cand = DimensionCandidate {
            width: clamped_w,
            height: clamped_h,
            color_type,
            bit_depth,
            confidence: 100.0,
            source: CandidateSource::ManualOverride,
            valid_filter_rows: clamped_h as usize,
            total_rows: clamped_h as usize,
            coherence_score: 0.0,
            preview_thumb: None,
        };

        match apply_dimension_candidate(&tab.doc, &cand) {
            Ok(new_doc) => {
                tab.clear_hover_preview();
                tab.clear_live_align();
                let undo_label = match lang {
                    Lang::Zh => format!("写入 IHDR 尺寸 {clamped_w}×{clamped_h}"),
                    Lang::En => format!("Write IHDR dims {clamped_w}×{clamped_h}"),
                };
                let dims_changed = old_dims != Some((clamped_w, clamped_h));
                tab.push_edit(undo_label, new_doc);
                tab.reset_view();
                if dims_changed {
                    tab.compare_mode = CompareMode::SingleModified;
                    tab.hold_original = false;
                }
                let toast = match lang {
                    Lang::Zh => {
                        format!("已写入 IHDR 尺寸 {clamped_w}×{clamped_h} 并重算 CRC-32")
                    }
                    Lang::En => {
                        format!("Wrote {clamped_w}×{clamped_h} to IHDR and refreshed CRC-32")
                    }
                };
                self.prefs.show_toast(ToastLevel::Success, toast);
                true
            }
            Err(err) => {
                let toast = match lang {
                    Lang::Zh => format!("写入 IHDR 失败：{err}"),
                    Lang::En => format!("Failed to write IHDR: {err}"),
                };
                self.prefs.show_toast(ToastLevel::Error, toast);
                false
            }
        }
    }

    /// Commits the active tab's current `live_align` `(width, height)` into `IHDR` with fresh
    /// CRC-32 via [`Self::commit_manual_dimensions`]. Returns `false` if no active tab or no
    /// active `live_align` exists, or if writing `IHDR` fails.
    #[allow(dead_code)]
    pub fn commit_live_align_to_ihdr(&mut self) -> bool {
        let Some((width, height)) = self
            .active_tab()
            .and_then(|tab| tab.live_align)
            .map(|align| (align.width, align.height))
        else {
            return false;
        };
        self.commit_manual_dimensions(width, height)
    }

    /// Enables or disables progressive Expert Details, syncing `workspace_mode` and the active tab's
    /// safety mode (preserving `FreeExperiment`) and bumping `mode_transition_seq`.
    #[allow(dead_code)]
    pub fn set_expert_details_open(&mut self, open: bool) {
        let mode = if open {
            WorkspaceMode::Expert
        } else {
            WorkspaceMode::Easy
        };
        let changed =
            self.prefs.expert_details_open != open || self.prefs.workspace_mode != mode;
        self.prefs.expert_details_open = open;
        self.prefs.workspace_mode = mode;

        if let Some(tab) = self.active_tab_mut() {
            if tab.safety_mode != EditSafetyMode::FreeExperiment {
                tab.safety_mode = match mode {
                    WorkspaceMode::Easy => EditSafetyMode::Guided,
                    WorkspaceMode::Expert => EditSafetyMode::ExpertWarn,
                };
            }
        }

        if changed {
            self.mode_transition_seq = self.mode_transition_seq.saturating_add(1);
        }
    }

    /// Toggles progressive Expert Details on or off.
    #[allow(dead_code)]
    pub fn toggle_expert_details(&mut self) {
        let next = !self.prefs.expert_details_open;
        self.set_expert_details_open(next);
    }

    /// Returns true if the active tab's PNG document is damaged (invalid signature, bad CRCs, or repair issues).
    #[allow(dead_code)]
    pub fn is_active_tab_damaged(&self) -> bool {
        self.active_tab().is_some_and(|tab| {
            if !tab.is_png() {
                return false;
            }
            !tab.doc.signature_valid
                || tab.doc.chunks.iter().any(|c| !c.crc_valid)
                || diagnose_png_repair(None, &tab.doc).is_damaged
        })
    }

    /// Switches the V2 Icon Rail to `ToolRailTab::Repair` and opens the drawer if the active tab is damaged.
    #[allow(dead_code)]
    pub fn auto_select_rail_for_active_tab(&mut self) {
        if self.is_active_tab_damaged() {
            let changed =
                self.prefs.active_rail_tab != ToolRailTab::Repair || !self.prefs.drawer_open;
            self.prefs.active_rail_tab = ToolRailTab::Repair;
            self.prefs.drawer_open = true;
            if changed {
                self.mode_transition_seq = self.mode_transition_seq.saturating_add(1);
            }
            self.clear_active_stego_spotlight_if_not_forensics();
            self.clear_active_ai_visual_overlay_if_not_ai_detect();
        }
    }

    /// Switches between Easy Studio and Expert Lab, syncing `expert_details_open` and the active tab's
    /// safety mode (unless it is already in `FreeExperiment`) and bumping `mode_transition_seq`.
    #[allow(dead_code)]
    pub fn set_workspace_mode(&mut self, mode: WorkspaceMode) {
        self.set_expert_details_open(mode.is_expert());
    }

    /// Reveals Expert Details, selects the first chunk matching `chunk_type` in the active tab,
    /// focuses `tab_focus` and its matching V2 Icon Rail drawer, and displays a helpful bilingual toast.
    #[allow(dead_code)]
    pub fn jump_to_chunk_in_expert(
        &mut self,
        chunk_type: ChunkType,
        tab_focus: ExpertInspectorTab,
    ) {
        let was_expert = self.prefs.expert_details_open && self.prefs.workspace_mode.is_expert();
        self.set_expert_details_open(true);
        if was_expert {
            self.mode_transition_seq = self.mode_transition_seq.saturating_add(1);
        }
        self.prefs.expert_inspector_tab = tab_focus;
        self.prefs.active_rail_tab = ToolRailTab::from_expert_inspector_tab(tab_focus);
        self.prefs.drawer_open = true;
        self.prefs.similarity_modal_open = false;
        self.show_authenticity_modal = false;
        self.show_welcome_overlay = false;
        self.clear_active_live_align_if_not_repair();
        self.clear_active_stego_spotlight_if_not_forensics();
        self.clear_active_ai_visual_overlay_if_not_ai_detect();

        let found_id = self
            .active_tab()
            .and_then(|tab| tab.doc.first_chunk(chunk_type))
            .map(|c| c.id);

        if let Some(id) = found_id {
            let modal_tab = match tab_focus {
                ExpertInspectorTab::Hex => ChunkEditorModalTab::Hex,
                _ => ChunkEditorModalTab::Structured,
            };
            self.open_chunk_editor_modal(id, modal_tab);
            let tag = chunk_type.display_string();
            let msg = match self.prefs.lang {
                Lang::Zh => format!("已切换至专家视图并定位到 {tag} 数据块"),
                Lang::En => format!("Jumped to {tag} chunk in Expert Lab"),
            };
            self.prefs.show_toast(ToastLevel::Info, msg);
        } else {
            let tag = chunk_type.display_string();
            let msg = match self.prefs.lang {
                Lang::Zh => format!("已切换至专家视图（当前文件不含 {tag} 数据块）"),
                Lang::En => format!("Switched to Expert Lab (no {tag} chunk in current file)"),
            };
            self.prefs.show_toast(ToastLevel::Info, msg);
        }
    }

    /// Reveals Expert Details, selects the exact `chunk_id` in the active tab, and focuses `tab_focus`
    /// along with its matching V2 Icon Rail drawer.
    #[allow(dead_code)]
    pub fn jump_to_chunk_id_in_expert(
        &mut self,
        chunk_id: ChunkId,
        tab_focus: ExpertInspectorTab,
    ) {
        let was_expert = self.prefs.expert_details_open && self.prefs.workspace_mode.is_expert();
        self.set_expert_details_open(true);
        if was_expert {
            self.mode_transition_seq = self.mode_transition_seq.saturating_add(1);
        }
        self.prefs.expert_inspector_tab = tab_focus;
        self.prefs.active_rail_tab = ToolRailTab::from_expert_inspector_tab(tab_focus);
        self.prefs.drawer_open = true;
        self.prefs.similarity_modal_open = false;
        self.show_authenticity_modal = false;
        self.show_welcome_overlay = false;
        self.clear_active_live_align_if_not_repair();
        self.clear_active_stego_spotlight_if_not_forensics();
        self.clear_active_ai_visual_overlay_if_not_ai_detect();

        let chunk_tag = self
            .active_tab()
            .and_then(|tab| tab.doc.chunk_by_id(chunk_id))
            .map(|c| c.chunk_type.display_string());

        if let Some(tag) = chunk_tag {
            let modal_tab = match tab_focus {
                ExpertInspectorTab::Hex => ChunkEditorModalTab::Hex,
                _ => ChunkEditorModalTab::Structured,
            };
            self.open_chunk_editor_modal(chunk_id, modal_tab);
            let msg = match self.prefs.lang {
                Lang::Zh => format!("已定位到专家视图的 {tag} ({chunk_id})"),
                Lang::En => format!("Selected {tag} ({chunk_id}) in Expert Lab"),
            };
            self.prefs.show_toast(ToastLevel::Info, msg);
        }
    }

    /// Opens the V2 Repair tool drawer and focuses the PNG Repair Studio inspector tab.
    pub fn jump_to_repair_studio(&mut self) {
        self.prefs.active_rail_tab = ToolRailTab::Repair;
        self.prefs.drawer_open = true;
        self.show_welcome_overlay = false;
        self.prefs.expert_inspector_tab = ExpertInspectorTab::Repair;
        self.mode_transition_seq = self.mode_transition_seq.saturating_add(1);
        self.clear_active_stego_spotlight_if_not_forensics();
        self.clear_active_ai_visual_overlay_if_not_ai_detect();
        let msg = match self.prefs.lang {
            Lang::Zh => "已打开「PNG 修复工坊」",
            Lang::En => "Opened PNG Repair Studio",
        };
        self.prefs.show_toast(ToastLevel::Info, msg);
    }

    /// Clears any active `HoverPreviewEffect::DragSimulation` across all open tabs.
    pub fn clear_all_drag_simulations(&mut self) {
        for tab in &mut self.tabs {
            tab.clear_drag_simulation();
        }
    }

    /// Copies a chunk from the currently active tab into `target_tab_idx` at its spec-legal slot,
    /// pushes an Undo entry on the target tab, activates the target tab, enables relevant preview
    /// switches (e.g. `apply_bkgd` for `bKGD`), clears active drag previews, shows a bilingual
    /// Success toast, and returns the toast message.
    pub fn transfer_chunk_to_tab(
        &mut self,
        source_chunk_id: ChunkId,
        target_tab_idx: usize,
    ) -> Result<String, CoreError> {
        if target_tab_idx >= self.tabs.len() {
            self.clear_all_drag_simulations();
            return Err(CoreError::IndexOutOfBounds {
                index: target_tab_idx,
                len: self.tabs.len(),
            });
        }

        let source_chunk = match self
            .active_tab()
            .and_then(|tab| tab.doc.chunk_by_id(source_chunk_id))
            .cloned()
        {
            Some(chunk) => chunk,
            None => {
                self.clear_all_drag_simulations();
                return Err(CoreError::ChunkNotFound(source_chunk_id));
            }
        };

        self.clear_all_drag_simulations();

        let expected_new_id = ChunkId(self.tabs[target_tab_idx].doc.next_chunk_id);
        let (new_doc, _detail_zh, _detail_en) =
            transfer_chunk_to_doc(&source_chunk, &self.tabs[target_tab_idx].doc)?;

        let ct = source_chunk.chunk_type;
        let code = ct.display_string();
        let lang = self.prefs.lang;
        let target_title = self.tabs[target_tab_idx].title.clone();
        let undo_label = match lang {
            Lang::Zh => format!("跨标签套用 [{code}]"),
            Lang::En => format!("Transfer [{code}] across tabs"),
        };

        let target_tab = &mut self.tabs[target_tab_idx];
        target_tab.push_edit(undo_label, new_doc);
        if ct == ChunkType::BKGD {
            target_tab.preview_options.apply_bkgd = true;
            target_tab.preview_options.override_bkgd = None;
            target_tab.mark_dirty_render();
        } else if ct == ChunkType::GAMA {
            target_tab.preview_options.apply_gamma = true;
            target_tab.preview_options.override_gamma = None;
            target_tab.mark_dirty_render();
        } else if ct == ChunkType::TRNS {
            target_tab.preview_options.apply_trns = true;
            target_tab.mark_dirty_render();
        }
        if target_tab.doc.chunk_by_id(expected_new_id).is_some() {
            target_tab.selected_chunk_id = Some(expected_new_id);
        }

        let switched_tab = self.active_tab != Some(target_tab_idx);
        if switched_tab {
            if let Some(prev_tab) = self.active_tab_mut() {
                prev_tab.clear_live_align();
            }
        }
        self.active_tab = Some(target_tab_idx);
        self.show_welcome_overlay = false;
        self.sync_chunk_editor_modal_after_tab_change(switched_tab);

        let msg = match lang {
            Lang::Zh => format!("已将 [{code}] 跨标签套用到 {target_title}"),
            Lang::En => format!("Applied [{code}] across tabs to {target_title}"),
        };
        self.prefs.show_toast(ToastLevel::Success, msg.clone());
        Ok(msg)
    }

    /// Applies a built-in preset PNG chunk block to `tab_idx` (optionally at `insert_index`),
    /// pushes an Undo entry, auto-enables `apply_bkgd` / `apply_gamma` when relevant so the
    /// visual change is immediately visible, selects the newly inserted chunk, switches to
    /// `tab_idx`, shows a bilingual Success toast, and returns the message.
    pub fn apply_preset_block_to_tab(
        &mut self,
        tab_idx: usize,
        kind: PresetBlockKind,
        insert_index: Option<usize>,
    ) -> Result<String, CoreError> {
        if tab_idx >= self.tabs.len() {
            self.clear_all_drag_simulations();
            return Err(CoreError::IndexOutOfBounds {
                index: tab_idx,
                len: self.tabs.len(),
            });
        }

        self.clear_all_drag_simulations();

        let lang = self.prefs.lang;
        let (preset_title, chunk_code) = list_preset_blocks()
            .into_iter()
            .find(|s| s.kind == kind)
            .map(|s| {
                (
                    tr(lang, s.title_zh, s.title_en).to_string(),
                    s.chunk_type.display_string(),
                )
            })
            .unwrap_or_else(|| (format!("{kind:?}"), "????".to_string()));

        let expected_new_id = ChunkId(self.tabs[tab_idx].doc.next_chunk_id);
        let new_doc = apply_preset_block_to_doc(&self.tabs[tab_idx].doc, kind, insert_index);

        let undo_label = match lang {
            Lang::Zh => format!("插入预设块：{preset_title}"),
            Lang::En => format!("Apply preset: {preset_title}"),
        };
        let target_title = self.tabs[tab_idx].title.clone();
        let switched_tab = self.active_tab != Some(tab_idx);

        let tab = &mut self.tabs[tab_idx];
        tab.push_edit(undo_label, new_doc);
        match kind {
            PresetBlockKind::CreamBkgd | PresetBlockKind::CharcoalBkgd => {
                tab.preview_options.apply_bkgd = true;
                tab.preview_options.override_bkgd = None;
                tab.mark_dirty_render();
            }
            PresetBlockKind::BrighterGamma | PresetBlockKind::DeeperGamma => {
                tab.preview_options.apply_gamma = true;
                tab.preview_options.override_gamma = None;
                tab.mark_dirty_render();
            }
            _ => {}
        }
        if tab.doc.chunk_by_id(expected_new_id).is_some() {
            tab.selected_chunk_id = Some(expected_new_id);
        }

        if switched_tab {
            if let Some(prev_tab) = self.active_tab_mut() {
                prev_tab.clear_live_align();
            }
        }
        self.active_tab = Some(tab_idx);
        self.show_welcome_overlay = false;
        self.sync_chunk_editor_modal_after_tab_change(switched_tab);

        let msg = if switched_tab {
            match lang {
                Lang::Zh => format!("已将 [{chunk_code}] {preset_title} 套用到 {target_title}"),
                Lang::En => format!("Applied [{chunk_code}] {preset_title} to {target_title}"),
            }
        } else {
            match lang {
                Lang::Zh => format!("已插入预设块 [{chunk_code}] {preset_title}"),
                Lang::En => format!("Applied preset [{chunk_code}] {preset_title}"),
            }
        };
        self.prefs.show_toast(ToastLevel::Success, msg.clone());
        Ok(msg)
    }

    /// Convenience wrapper applying a built-in preset PNG chunk block to the active tab.
    pub fn apply_preset_block_to_active(
        &mut self,
        kind: PresetBlockKind,
        insert_index: Option<usize>,
    ) -> Result<String, CoreError> {
        let idx = self.active_tab.ok_or(CoreError::IndexOutOfBounds {
            index: 0,
            len: self.tabs.len(),
        })?;
        self.apply_preset_block_to_tab(idx, kind, insert_index)
    }

    /// Flushes queued stale GPU images across all open tabs on the active `window`.
    pub fn drain_all_stale_images(&mut self, window: &mut Window) {
        for tab in &mut self.tabs {
            tab.drain_stale_images(window);
        }
    }

    /// Ensures the active tab's decoded CPU buffers and base GPU textures (`orig_img`, `mod_img`,
    /// `diff_img`) are up to date with `render_revision`.
    pub fn ensure_active_base_textures(&mut self) {
        let Some(tab) = self.active_tab_mut() else {
            return;
        };
        if !tab.needs_render_refresh() {
            return;
        }

        if !tab.is_png() {
            // Non-PNG generic image tabs already carry their decoded `orig_decode`/`mod_decode`
            // and GPU textures (`orig_img`/`mod_img`). Do NOT call `decode_document(&tab.doc, ...)`
            // on the placeholder empty `PngDocument`.
            if tab.orig_img.is_none() {
                if let Some(orig_dec) = tab.orig_decode.as_ref() {
                    let orig_handle = rgba_to_render_image(&orig_dec.image);
                    tab.replace_orig_img(Some(orig_handle));
                }
            }
            if tab.mod_img.is_none() {
                if let Some(mod_dec) = tab.mod_decode.as_ref() {
                    let mod_handle = rgba_to_render_image(&mod_dec.image);
                    tab.replace_mod_img(Some(mod_handle));
                }
            }
            if let Some(mod_dec) = tab.mod_decode.as_ref() {
                let baseline_img = tab
                    .compare_external
                    .as_ref()
                    .map(|(_, buf, _)| buf)
                    .or_else(|| tab.orig_decode.as_ref().map(|d| &d.image));
                if let Some(base_buf) = baseline_img {
                    let diff_buf = render_diff_heatmap(base_buf, &mod_dec.image);
                    let diff_handle = rgba_to_render_image(&diff_buf);
                    tab.replace_diff_img(Some(diff_handle));
                } else {
                    tab.replace_diff_img(None);
                }
            }
            tab.cached_render_revision = tab.render_revision;
            return;
        }

        if tab.orig_decode.is_none() {
            if let Ok(orig_dec) = decode_document(&tab.original_doc, &PreviewOptions::default()) {
                let orig_handle = rgba_to_render_image(&orig_dec.image);
                tab.replace_orig_img(Some(orig_handle));
                tab.orig_decode = Some(orig_dec);
            }
        }

        match decode_document(&tab.doc, &tab.preview_options) {
            Ok(mod_dec) => {
                let mod_handle = rgba_to_render_image(&mod_dec.image);
                tab.replace_mod_img(Some(mod_handle));

                let baseline_img = tab
                    .compare_external
                    .as_ref()
                    .map(|(_, buf, _)| buf)
                    .or_else(|| tab.orig_decode.as_ref().map(|d| &d.image));

                if let Some(base_buf) = baseline_img {
                    let diff_buf = render_diff_heatmap(base_buf, &mod_dec.image);
                    let diff_handle = rgba_to_render_image(&diff_buf);
                    tab.replace_diff_img(Some(diff_handle));
                } else {
                    tab.replace_diff_img(None);
                }

                tab.mod_decode = Some(mod_dec);
            }
            Err(_) => {
                tab.mod_decode = None;
                tab.replace_mod_img(None);
                tab.replace_diff_img(None);
            }
        }

        tab.cached_render_revision = tab.render_revision;
    }
}

/// Maps an ONNX `AiModelPreset` to its core forensic `ModelSpecialty`.
#[allow(dead_code)]
pub const fn preset_to_model_specialty(preset: AiModelPreset) -> ModelSpecialty {
    match preset {
        AiModelPreset::Frontier2026Fp16 => ModelSpecialty::FrontierModernAi,
        AiModelPreset::DeepfakeV2Int8 => ModelSpecialty::FaceDeepfake,
        AiModelPreset::AiDeepfakeReal3Class => ModelSpecialty::ThreeClassSynthetic,
        AiModelPreset::CommunityForensicsViT => ModelSpecialty::CrossGeneratorForensics,
        AiModelPreset::DistilledInt8 => ModelSpecialty::GeneralLightweight,
        AiModelPreset::SmogyInt8 => ModelSpecialty::LegacyDiffusion,
        AiModelPreset::Custom => ModelSpecialty::Custom,
    }
}

fn clean_unit_prob(p: f32) -> f32 {
    if p.is_finite() {
        p.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn raw_three_class_to_core(tc: onnx_ai::RawThreeClassProbs) -> ThreeClassProbs {
    ThreeClassProbs {
        artificial: clean_unit_prob(tc.artificial),
        deepfake: clean_unit_prob(tc.deepfake),
        real: clean_unit_prob(tc.real),
    }
}

/// Converts raw multi-model ONNX inference output (`onnx_ai::RawEnsembleRunOutput`) into a
/// specialist-weighted, disagreement-aware `lovely_png_core::NeuralEnsembleReport`.
#[allow(dead_code)]
pub fn raw_ensemble_to_core_report(raw: &onnx_ai::RawEnsembleRunOutput) -> NeuralEnsembleReport {
    let mut model_entries: Vec<PerModelEnsembleEntry> = raw
        .model_runs
        .iter()
        .map(|run| {
            let specialty = preset_to_model_specialty(run.preset);
            build_per_model_ensemble_entry(
                &run.model_id,
                &run.model_name,
                specialty,
                run.global_ai_prob,
                run.face_max_prob,
                run.local_max_prob,
                run.background_median_prob,
                run.three_class_global.map(raw_three_class_to_core),
                run.three_class_face.map(raw_three_class_to_core),
                run.tta_views,
                run.inference_ms,
            )
        })
        .collect();

    let has_non_legacy = raw
        .model_runs
        .iter()
        .any(|r| preset_to_model_specialty(r.preset) != ModelSpecialty::LegacyDiffusion);

    // Aggregate per-face scores across all models for each detected YuNet face bounding box.
    // `mean_fake_prob` uses specialist `face_weight()`, while `best_fake_prob` and
    // `top_model_name` restrict to non-legacy models whenever `has_non_legacy == true`.
    let face_boxes: Vec<onnx_ai::YunetFaceBox> = if !raw.detected_faces.is_empty() {
        raw.detected_faces.clone()
    } else {
        raw.model_runs
            .iter()
            .find(|r| !r.face_predictions.is_empty())
            .map(|r| {
                r.face_predictions
                    .iter()
                    .map(|fp| onnx_ai::YunetFaceBox {
                        x: fp.x,
                        y: fp.y,
                        width: fp.width,
                        height: fp.height,
                        score: fp.detect_score,
                    })
                    .collect()
            })
            .unwrap_or_default()
    };

    let mut detected_faces: Vec<DetectedFaceRegion> = Vec::with_capacity(face_boxes.len());
    for (face_idx, face_box) in face_boxes.iter().enumerate() {
        let mut weighted_prob_sum = 0.0_f64;
        let mut weight_total = 0.0_f64;

        let mut non_legacy_best_prob = 0.0_f32;
        let mut non_legacy_best_weight = -1.0_f32;
        let mut non_legacy_top_model = String::new();
        let mut non_legacy_count = 0usize;

        let mut all_best_prob = 0.0_f32;
        let mut all_best_weight = -1.0_f32;
        let mut all_top_model = String::new();
        let mut all_count = 0usize;

        for (run, entry) in raw.model_runs.iter().zip(&mut model_entries) {
            let pred = run
                .face_predictions
                .get(face_idx)
                .filter(|fp| {
                    fp.x == face_box.x
                        && fp.y == face_box.y
                        && fp.width == face_box.width
                        && fp.height == face_box.height
                })
                .or_else(|| {
                    run.face_predictions.iter().find(|fp| {
                        fp.x == face_box.x
                            && fp.y == face_box.y
                            && fp.width == face_box.width
                            && fp.height == face_box.height
                    })
                });

            entry.face_scores.push(pred.map(|fp| clean_unit_prob(fp.fake_prob)));
            if let Some(fp) = pred {
                let p = clean_unit_prob(fp.fake_prob);
                let specialty = preset_to_model_specialty(run.preset);
                let w = specialty.face_weight();
                weighted_prob_sum += f64::from(p) * f64::from(w);
                weight_total += f64::from(w);
                all_count += 1;

                let is_better_all = all_count == 1
                    || p > all_best_prob + 1e-6
                    || ((p - all_best_prob).abs() <= 1e-6 && w > all_best_weight);
                if is_better_all {
                    all_best_prob = p;
                    all_best_weight = w;
                    all_top_model = run.model_name.clone();
                }

                if specialty != ModelSpecialty::LegacyDiffusion {
                    non_legacy_count += 1;
                    let is_better_nl = non_legacy_count == 1
                        || p > non_legacy_best_prob + 1e-6
                        || ((p - non_legacy_best_prob).abs() <= 1e-6
                            && w > non_legacy_best_weight);
                    if is_better_nl {
                        non_legacy_best_prob = p;
                        non_legacy_best_weight = w;
                        non_legacy_top_model = run.model_name.clone();
                    }
                }
            }
        }

        let (best_fake_prob, top_model_name) = if has_non_legacy && non_legacy_count > 0 {
            (non_legacy_best_prob, non_legacy_top_model)
        } else {
            (all_best_prob, all_top_model)
        };

        let mean_fake_prob = if weight_total > 0.0 {
            (weighted_prob_sum / weight_total).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };

        detected_faces.push(DetectedFaceRegion {
            x: face_box.x,
            y: face_box.y,
            width: face_box.width,
            height: face_box.height,
            detect_score: clean_unit_prob(face_box.score),
            best_fake_prob,
            mean_fake_prob,
            top_model_name,
        });
    }

    // Aggregate per-tile spatial predictions across all models using specialist-weighted fusion:
    // restrict to non-legacy models whenever `has_non_legacy == true`, blending
    // `0.65 * weighted_mean + 0.35 * non_legacy_max` so a single noisy tile never paints the
    // whole image solid red while real localized face-swaps remain bright coral-red.
    let mut canonical_tiles: Vec<(u32, u32, u32, u32, bool)> = Vec::new();
    for run in &raw.model_runs {
        for tile in &run.local_tiles {
            if let Some(existing) = canonical_tiles.iter_mut().find(|t| {
                t.0 == tile.x && t.1 == tile.y && t.2 == tile.width && t.3 == tile.height
            }) {
                existing.4 |= tile.is_face;
            } else {
                canonical_tiles.push((tile.x, tile.y, tile.width, tile.height, tile.is_face));
            }
        }
    }

    let mut local_tiles: Vec<NeuralTileScore> = Vec::with_capacity(canonical_tiles.len());
    for (tile_idx, &(tx, ty, tw, th, is_face_region)) in canonical_tiles.iter().enumerate() {
        let mut non_legacy_weighted_sum = 0.0_f64;
        let mut non_legacy_weight_total = 0.0_f64;
        let mut non_legacy_max = 0.0_f32;
        let mut non_legacy_best_weight = -1.0_f32;
        let mut non_legacy_top_model = String::new();
        let mut non_legacy_count = 0usize;

        let mut all_weighted_sum = 0.0_f64;
        let mut all_weight_total = 0.0_f64;
        let mut all_max = 0.0_f32;
        let mut all_best_weight = -1.0_f32;
        let mut all_top_model = String::new();
        let mut all_count = 0usize;

        for (run, entry) in raw.model_runs.iter().zip(&mut model_entries) {
            let pred = run
                .local_tiles
                .get(tile_idx)
                .filter(|t| t.x == tx && t.y == ty && t.width == tw && t.height == th)
                .or_else(|| {
                    run.local_tiles
                        .iter()
                        .find(|t| t.x == tx && t.y == ty && t.width == tw && t.height == th)
                });

            entry.tile_scores.push(pred.map(|tp| clean_unit_prob(tp.fake_prob)));
            if let Some(tp) = pred {
                let p = clean_unit_prob(tp.fake_prob);
                let specialty = preset_to_model_specialty(run.preset);
                if specialty == ModelSpecialty::FaceDeepfake && !is_face_region {
                    // Preserve the raw observation, but keep the face specialist
                    // out of the background heatmap.
                    continue;
                }
                let w = specialty.local_weight();

                all_weighted_sum += f64::from(p) * f64::from(w);
                all_weight_total += f64::from(w);
                all_count += 1;
                if all_count == 1
                    || p > all_max + 1e-6
                    || ((p - all_max).abs() <= 1e-6 && w > all_best_weight)
                {
                    all_max = p;
                    all_best_weight = w;
                    all_top_model = run.model_name.clone();
                }

                if specialty != ModelSpecialty::LegacyDiffusion {
                    non_legacy_weighted_sum += f64::from(p) * f64::from(w);
                    non_legacy_weight_total += f64::from(w);
                    non_legacy_count += 1;
                    if non_legacy_count == 1
                        || p > non_legacy_max + 1e-6
                        || ((p - non_legacy_max).abs() <= 1e-6 && w > non_legacy_best_weight)
                    {
                        non_legacy_max = p;
                        non_legacy_best_weight = w;
                        non_legacy_top_model = run.model_name.clone();
                    }
                }
            }
        }

        let (fake_prob, top_model_name) = if has_non_legacy && non_legacy_count > 0 {
            let weighted_mean = if non_legacy_weight_total > 0.0 {
                (non_legacy_weighted_sum / non_legacy_weight_total).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };
            let blended = (0.65 * weighted_mean + 0.35 * non_legacy_max).clamp(0.0, 1.0);
            (blended, non_legacy_top_model)
        } else {
            let weighted_mean = if all_weight_total > 0.0 {
                (all_weighted_sum / all_weight_total).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };
            let blended = (0.65 * weighted_mean + 0.35 * all_max).clamp(0.0, 1.0);
            (blended, all_top_model)
        };

        local_tiles.push(NeuralTileScore {
            x: tx,
            y: ty,
            width: tw,
            height: th,
            is_face_region,
            fake_prob: clean_unit_prob(fake_prob),
            top_model_name,
        });
    }

    let mut report = summarize_neural_ensemble(
        model_entries,
        detected_faces,
        local_tiles,
        raw.face_detector_used,
    );
    report.total_inference_ms = raw.total_inference_ms;
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Opt-in regression test using the local runtime, cached models and user-supplied images.
    #[test]
    #[ignore = "requires cached ONNX models and LOVELY_TEST_IMAGES"]
    fn offline_fixture_comparison() {
        let paths = std::env::var_os("LOVELY_TEST_IMAGES")
            .expect("set LOVELY_TEST_IMAGES to an image path list");
        let models = onnx_ai::cached_runnable_presets(None);
        for path in std::env::split_paths(&paths) {
            let raw = std::fs::read(&path).unwrap();
            let img = image::load_from_memory(&raw).unwrap().into_rgba8();
            let pixels =
                RgbaImageBuffer::from_raw(img.width(), img.height(), img.into_raw()).unwrap();
            let name = path.file_name().unwrap().to_string_lossy();
            let mut report = analyze_authenticity_generic(
                &raw,
                &pixels,
                ImageSourceFormat::Other,
                FileContextHint {
                    file_name: Some(name.to_string()),
                    ..Default::default()
                },
                DEFAULT_ELA_QUALITY,
                DEFAULT_ELA_SCALE,
            );
            let options = onnx_ai::InferenceOptions {
                backend: onnx_ai::InferenceBackend::Cpu,
                tta: true,
                ..Default::default()
            };
            let mut result = onnx_ai::run_balanced_ensemble_inference(
                &pixels,
                &models,
                None,
                options,
                true,
                |_, _, _| {},
            )
            .unwrap();
            assert_eq!(result.model_runs.len(), models.len());
            for run in &result.model_runs {
                let single =
                    onnx_ai::run_onnx_ai_inference(&pixels, run.preset, None, options).unwrap();
                assert!(
                    (single.ai_probability - run.global_ai_prob).abs() < 1e-5,
                    "{name}, {}: single {} vs ensemble {}",
                    run.model_id,
                    single.ai_probability,
                    run.global_ai_prob,
                );
            }
            for group in ["cached", "recommended"] {
                if group == "recommended" {
                    result
                        .model_runs
                        .retain(|m| onnx_ai::RECOMMENDED_ENSEMBLE_PRESETS.contains(&m.preset));
                    if result.model_runs.len() != onnx_ai::RECOMMENDED_ENSEMBLE_PRESETS.len() {
                        continue;
                    }
                }
                fuse_authenticity_ensemble(&mut report, raw_ensemble_to_core_report(&result));
                eprintln!(
                    "{name} {group} ({} models) {:?} -> {:?}",
                    result.model_runs.len(),
                    report.ai_report.verdict,
                    report.verdict
                );
            }
        }
    }

    fn sample_doc(id: &str) -> PngDocument {
        generate_sample_png(id).expect("built-in sample should generate")
    }

    #[test]
    fn drag_simulation_preview_options_merges_and_dedups_disabled_chunks() {
        let doc = sample_doc("studio_demo");
        let base = PreviewOptions {
            disabled_chunk_ids: vec![ChunkId(2), ChunkId(5)],
            ..PreviewOptions::default()
        };
        let sim = LiveDragPreview {
            label_zh: "预览移除".into(),
            label_en: "Preview remove".into(),
            tone: DragInsertionTone::Delete,
            preview_doc: doc,
            extra_disabled: vec![ChunkId(5), ChunkId(9), ChunkId(9)],
            source_key: 1,
            slot_key: 2,
        };
        let eff = HoverPreviewEffect::DragSimulation(Box::new(sim));
        assert!(eff.is_active());
        let merged = eff.apply_to_preview_options(&base);
        assert_eq!(
            merged.disabled_chunk_ids,
            vec![ChunkId(2), ChunkId(5), ChunkId(9)]
        );
    }

    #[test]
    fn document_tab_mute_toggle_clear_and_prune_keep_preview_options_synced() {
        let doc = sample_doc("studio_demo");
        let text_id = doc.first_chunk(ChunkType::TEXT).unwrap().id;
        let gama_id = doc.first_chunk(ChunkType::GAMA).unwrap().id;

        let mut tab = DocumentTab::new(1, "studio.png", None, true, doc.clone());
        let rev0 = tab.render_revision;

        // Toggle mute ON
        assert!(tab.toggle_chunk_mute(text_id));
        assert!(tab.is_chunk_muted(text_id));
        assert_eq!(tab.preview_options.disabled_chunk_ids, vec![text_id]);
        assert!(tab.render_revision > rev0);

        // Mute second chunk, then remove it via push_edit -> stale ID must be pruned
        assert!(tab.toggle_chunk_mute(gama_id));
        assert_eq!(tab.muted_chunk_ids, vec![text_id, gama_id]);
        let mut without_gama = tab.doc.clone();
        without_gama.remove_chunk(gama_id).unwrap();
        tab.push_edit("Remove gAMA", without_gama);
        assert!(!tab.is_chunk_muted(gama_id));
        assert!(tab.is_chunk_muted(text_id));
        assert_eq!(tab.preview_options.disabled_chunk_ids, vec![text_id]);

        // Undo restores gAMA (unmuted), text stays muted
        assert!(tab.undo().is_some());
        assert!(tab.is_chunk_muted(text_id));
        assert!(!tab.is_chunk_muted(gama_id));

        // Clear all mutes
        let rev_before_clear = tab.render_revision;
        tab.clear_muted_chunks();
        assert!(tab.muted_chunk_ids.is_empty());
        assert!(tab.preview_options.disabled_chunk_ids.is_empty());
        assert!(tab.render_revision > rev_before_clear);

        // Toggle OFF when already unmuted -> adds then removes cleanly
        assert!(tab.toggle_chunk_mute(text_id));
        assert!(!tab.toggle_chunk_mute(text_id));
        assert!(tab.muted_chunk_ids.is_empty());
        assert!(tab.preview_options.disabled_chunk_ids.is_empty());
    }

    #[test]
    fn drag_simulation_deduplicates_identical_slot_and_clears_selectively() {
        let doc = sample_doc("studio_demo");
        let mut tab = DocumentTab::new(1, "studio.png", None, true, doc.clone());

        let sim_a = LiveDragPreview {
            label_zh: "合法插入".into(),
            label_en: "Valid insert".into(),
            tone: DragInsertionTone::Valid,
            preview_doc: doc.clone(),
            extra_disabled: vec![],
            source_key: 10,
            slot_key: 3,
        };
        tab.set_drag_simulation(sim_a.clone());
        let rev1 = tab.hover_revision;
        assert!(matches!(
            tab.hover_preview,
            HoverPreviewEffect::DragSimulation(_)
        ));

        // Same (source_key, slot_key, tone) must NOT bump hover_revision
        tab.set_drag_simulation(sim_a);
        assert_eq!(tab.hover_revision, rev1);

        // Different slot_key MUST bump hover_revision
        tab.set_drag_simulation(LiveDragPreview {
            label_zh: "吸附插入".into(),
            label_en: "Snapped insert".into(),
            tone: DragInsertionTone::Snapped,
            preview_doc: doc,
            extra_disabled: vec![],
            source_key: 10,
            slot_key: 4,
        });
        assert!(tab.hover_revision > rev1);

        // clear_drag_simulation clears DragSimulation
        tab.clear_drag_simulation();
        assert_eq!(tab.hover_preview, HoverPreviewEffect::None);

        // clear_drag_simulation must NOT clobber non-DragSimulation hover effects
        tab.set_hover_preview(HoverPreviewEffect::OverrideGamma(0.65));
        let rev_gamma = tab.hover_revision;
        tab.clear_drag_simulation();
        assert_eq!(tab.hover_preview, HoverPreviewEffect::OverrideGamma(0.65));
        assert_eq!(tab.hover_revision, rev_gamma);
    }

    #[test]
    fn app_store_cross_tab_transfer_and_preset_block_apply() {
        let mut store = AppStore::new();
        let tab0_idx = store.open_sample("pixel_palette").unwrap();
        let tab1_idx = store.open_sample("studio_demo").unwrap();
        store.select_tab(tab0_idx);

        // Activate a drag simulation on tab 0 to verify transfer clears it
        let tab0_doc = store.tabs[tab0_idx].doc.clone();
        store.tabs[tab0_idx].set_drag_simulation(LiveDragPreview {
            label_zh: "跨标签".into(),
            label_en: "Cross-tab".into(),
            tone: DragInsertionTone::Valid,
            preview_doc: tab0_doc,
            extra_disabled: vec![],
            source_key: 1,
            slot_key: 1,
        });

        let bkgd_id = store.tabs[tab0_idx]
            .doc
            .first_chunk(ChunkType::BKGD)
            .unwrap()
            .id;
        let msg = store.transfer_chunk_to_tab(bkgd_id, tab1_idx).unwrap();
        assert!(msg.contains("[bKGD]"));
        assert_eq!(store.active_tab, Some(tab1_idx));
        assert_eq!(store.tabs[tab0_idx].hover_preview, HoverPreviewEffect::None);
        assert!(store.tabs[tab1_idx].preview_options.apply_bkgd);
        assert!(store.tabs[tab1_idx].can_undo());
        assert_eq!(
            store.tabs[tab1_idx].selected_chunk().unwrap().chunk_type,
            ChunkType::BKGD
        );

        // Rejects IHDR transfer cleanly
        let ihdr_id = store.tabs[tab1_idx]
            .doc
            .first_chunk(ChunkType::IHDR)
            .unwrap()
            .id;
        assert!(store.transfer_chunk_to_tab(ihdr_id, tab0_idx).is_err());

        // Apply CreamBkgd preset to tab 0 (switches active tab + enables apply_bkgd)
        store.tabs[tab0_idx].preview_options.apply_bkgd = false;
        let preset_msg = store
            .apply_preset_block_to_tab(tab0_idx, PresetBlockKind::CreamBkgd, None)
            .unwrap();
        assert!(preset_msg.contains("[bKGD]"));
        assert_eq!(store.active_tab, Some(tab0_idx));
        assert!(store.tabs[tab0_idx].preview_options.apply_bkgd);
        assert_eq!(
            store.tabs[tab0_idx].selected_chunk().unwrap().chunk_type,
            ChunkType::BKGD
        );

        // Apply DeeperGamma preset to active tab at explicit index
        store.tabs[tab0_idx].preview_options.apply_gamma = false;
        let gamma_msg = store
            .apply_preset_block_to_active(PresetBlockKind::DeeperGamma, Some(1))
            .unwrap();
        assert!(gamma_msg.contains("[gAMA]"));
        assert!(store.tabs[tab0_idx].preview_options.apply_gamma);
        assert_eq!(
            store.tabs[tab0_idx].selected_chunk().unwrap().chunk_type,
            ChunkType::GAMA
        );
    }

    #[test]
    fn v2_rail_drawer_and_expert_details_transitions_stay_synced() {
        let mut store = AppStore::new();
        assert_eq!(store.prefs.active_rail_tab, ToolRailTab::Blocks);
        assert!(store.prefs.drawer_open);
        assert!(store.prefs.expert_details_open);
        assert_eq!(store.prefs.workspace_mode, WorkspaceMode::Expert);

        store.open_sample("studio_demo").unwrap();
        assert!(!store.show_welcome_overlay);

        // Re-clicking active open tab collapses drawer
        let seq0 = store.mode_transition_seq;
        store.select_rail_tab(ToolRailTab::Blocks);
        assert!(!store.prefs.drawer_open);
        assert_eq!(store.prefs.active_rail_tab, ToolRailTab::Blocks);

        // Clicking same tab while collapsed re-opens drawer and bumps transition seq
        store.select_rail_tab(ToolRailTab::Blocks);
        assert!(store.prefs.drawer_open);
        assert!(store.mode_transition_seq > seq0);

        // Clicking a different tab switches panel, keeps drawer open, hides welcome overlay
        store.show_welcome_overlay = true;
        let seq1 = store.mode_transition_seq;
        store.select_rail_tab(ToolRailTab::Palette);
        assert_eq!(store.prefs.active_rail_tab, ToolRailTab::Palette);
        assert!(store.prefs.drawer_open);
        assert!(!store.show_welcome_overlay);
        assert!(store.mode_transition_seq > seq1);

        // Clicking active tab while welcome overlay is visible hides welcome instead of collapsing
        store.show_welcome_overlay = true;
        store.select_rail_tab(ToolRailTab::Palette);
        assert!(store.prefs.drawer_open);
        assert!(!store.show_welcome_overlay);

        // open_rail_tab never toggles closed on repeat call
        store.open_rail_tab(ToolRailTab::Palette);
        assert!(store.prefs.drawer_open);
        store.set_drawer_open(false);
        assert!(!store.prefs.drawer_open);
        store.open_rail_tab(ToolRailTab::Privacy);
        assert!(store.prefs.drawer_open);
        assert_eq!(store.prefs.active_rail_tab, ToolRailTab::Privacy);

        // Expert details syncs workspace_mode + safety_mode and preserves FreeExperiment
        store.toggle_expert_details();
        assert!(!store.prefs.expert_details_open);
        assert_eq!(store.prefs.workspace_mode, WorkspaceMode::Easy);
        assert_eq!(
            store.active_tab().unwrap().safety_mode,
            EditSafetyMode::Guided
        );

        store.toggle_expert_details();
        assert!(store.prefs.expert_details_open);
        assert_eq!(store.prefs.workspace_mode, WorkspaceMode::Expert);
        assert_eq!(
            store.active_tab().unwrap().safety_mode,
            EditSafetyMode::ExpertWarn
        );

        store.active_tab_mut().unwrap().safety_mode = EditSafetyMode::FreeExperiment;
        store.set_workspace_mode(WorkspaceMode::Easy);
        assert!(!store.prefs.expert_details_open);
        assert_eq!(store.prefs.workspace_mode, WorkspaceMode::Easy);
        assert_eq!(
            store.active_tab().unwrap().safety_mode,
            EditSafetyMode::FreeExperiment
        );

        // jump_to_repair_studio opens Repair drawer without clobbering expert_details_open
        store.set_drawer_open(false);
        store.show_welcome_overlay = true;
        let seq_repair = store.mode_transition_seq;
        store.jump_to_repair_studio();
        assert_eq!(store.prefs.active_rail_tab, ToolRailTab::Repair);
        assert!(store.prefs.drawer_open);
        assert!(!store.show_welcome_overlay);
        assert_eq!(store.prefs.expert_inspector_tab, ExpertInspectorTab::Repair);
        assert!(!store.prefs.expert_details_open);
        assert!(store.mode_transition_seq > seq_repair);

        // jump_to_chunk_in_expert & jump_to_chunk_id_in_expert reveal expert details, map rail tabs,
        // and open the Dedicated Chunk Editor Modal
        store.set_drawer_open(false);
        store.jump_to_chunk_in_expert(ChunkType::GAMA, ExpertInspectorTab::Forensics);
        assert!(store.prefs.expert_details_open);
        assert_eq!(store.prefs.workspace_mode, WorkspaceMode::Expert);
        assert_eq!(store.prefs.active_rail_tab, ToolRailTab::Forensics);
        assert!(store.prefs.drawer_open);
        let gama_id = store.active_tab().unwrap().selected_chunk().unwrap().id;
        assert_eq!(
            store.active_tab().unwrap().selected_chunk().unwrap().chunk_type,
            ChunkType::GAMA
        );
        assert_eq!(
            store.prefs.chunk_editor_modal.as_ref().map(|m| (m.chunk_id, m.tab)),
            Some((gama_id, ChunkEditorModalTab::Structured))
        );

        let ihdr_id = store
            .active_tab()
            .unwrap()
            .doc
            .first_chunk(ChunkType::IHDR)
            .unwrap()
            .id;
        store.set_drawer_open(false);
        store.jump_to_chunk_id_in_expert(ihdr_id, ExpertInspectorTab::Hex);
        assert_eq!(store.prefs.active_rail_tab, ToolRailTab::Blocks);
        assert!(store.prefs.drawer_open);
        assert_eq!(store.active_tab().unwrap().selected_chunk_id, Some(ihdr_id));
        assert_eq!(
            store.prefs.chunk_editor_modal.as_ref().map(|m| (m.chunk_id, m.tab)),
            Some((ihdr_id, ChunkEditorModalTab::Hex))
        );

        store.jump_to_chunk_id_in_expert(ihdr_id, ExpertInspectorTab::Diagnostics);
        assert_eq!(store.prefs.active_rail_tab, ToolRailTab::Forensics);

        store.jump_to_chunk_id_in_expert(ihdr_id, ExpertInspectorTab::Repair);
        assert_eq!(store.prefs.active_rail_tab, ToolRailTab::Repair);
    }

    #[test]
    fn auto_select_rail_detects_damaged_documents_and_ignores_healthy_ones() {
        let mut store = AppStore::new();
        store.open_sample("studio_demo").unwrap();
        store.open_rail_tab(ToolRailTab::Palette);
        store.auto_select_rail_for_active_tab();
        assert_eq!(store.prefs.active_rail_tab, ToolRailTab::Palette);
        assert!(!store.is_active_tab_damaged());

        // Corrupt a chunk CRC -> auto_select_rail_for_active_tab switches to Repair and opens drawer
        let mut broken_doc = sample_doc("studio_demo");
        let text_id = broken_doc.first_chunk(ChunkType::TEXT).unwrap().id;
        let orig_b = broken_doc.chunk_by_id(text_id).unwrap().data[0];
        broken_doc
            .patch_chunk_byte(text_id, 0, orig_b ^ 0xFF, false)
            .unwrap();
        store.open_document("corrupt_crc.png", None, false, broken_doc);
        store.open_rail_tab(ToolRailTab::Blocks);
        store.set_drawer_open(false);
        assert!(store.is_active_tab_damaged());

        store.auto_select_rail_for_active_tab();
        assert_eq!(store.prefs.active_rail_tab, ToolRailTab::Repair);
        assert!(store.prefs.drawer_open);
    }

    #[test]
    fn live_dimension_align_calculations_clamping_and_lowercase_ihdr() {
        // Indexed 8-bit PNG (pixel_palette) -> stride = 1 + width
        let mut pal_doc = sample_doc("pixel_palette");
        let ihdr_id = pal_doc.first_chunk(ChunkType::IHDR).unwrap().id;
        pal_doc.chunk_by_id_mut(ihdr_id).unwrap().chunk_type = ChunkType(*b"ihdr");

        let exact = LiveDimensionAlign::for_document(&pal_doc, 128, 64, Some(64 * 129));
        assert_eq!(exact.width, 128);
        assert_eq!(exact.height, 64);
        assert_eq!(exact.color_type, ColorType::Indexed);
        assert_eq!(exact.bit_depth, 8);
        assert_eq!(exact.stride_bytes, 129);
        assert_eq!(exact.expected_idat_bytes, 64 * 129);
        assert!(exact.exact_fit());
        assert_eq!(exact.byte_delta(), Some(0));
        assert_eq!(exact.auto_fit_height(), Some(64));

        // Expected > actual -> positive byte_delta (oversized canvas)
        let taller = LiveDimensionAlign::for_document(&pal_doc, 128, 70, Some(64 * 129));
        assert!(!taller.exact_fit());
        assert_eq!(taller.byte_delta(), Some(6 * 129));
        assert_eq!(taller.auto_fit_height(), Some(64));

        // Expected < actual -> negative byte_delta (leftover bytes in stream)
        let shorter = LiveDimensionAlign::for_document(&pal_doc, 128, 60, Some(64 * 129));
        assert!(!shorter.exact_fit());
        assert_eq!(shorter.byte_delta(), Some(-(4 * 129)));

        // Unknown actual IDAT size
        let unknown = LiveDimensionAlign::for_document(&pal_doc, 0, 99_999, None);
        assert_eq!(unknown.width, 1);
        assert_eq!(unknown.height, LIVE_ALIGN_MAX_DIM);
        assert!(!unknown.exact_fit());
        assert_eq!(unknown.byte_delta(), None);
        assert_eq!(unknown.auto_fit_height(), None);
    }

    #[test]
    fn document_tab_live_align_preserves_actual_idat_and_clears_on_edits_undo_redo() {
        let doc = sample_doc("studio_demo");
        let mut tab = DocumentTab::new(1, "studio.png", None, true, doc);
        assert!(tab.live_align.is_none());

        // Set initial live_align with known actual_idat_bytes
        let actual_bytes = 256 * (256 * 4 + 1);
        tab.set_live_align(200, 180, Some(actual_bytes));
        let a1 = tab.live_align.expect("live_align should be active");
        assert_eq!((a1.width, a1.height), (200, 180));
        assert_eq!(a1.actual_idat_bytes, Some(actual_bytes));

        // Updating dimensions with `None` preserves existing actual_idat_bytes
        tab.set_live_align(256, 256, None);
        let a2 = tab.live_align.expect("live_align should stay active");
        assert_eq!((a2.width, a2.height), (256, 256));
        assert_eq!(a2.actual_idat_bytes, Some(actual_bytes));
        assert!(a2.exact_fit());

        // Explicit clear
        tab.clear_live_align();
        assert!(tab.live_align.is_none());

        // push_edit clears live_align automatically
        tab.set_live_align(120, 120, Some(actual_bytes));
        let mut edited = tab.doc.clone();
        let text_id = edited.first_chunk(ChunkType::TEXT).unwrap().id;
        edited.remove_chunk(text_id).unwrap();
        tab.push_edit("Remove tEXt", edited);
        assert!(tab.live_align.is_none());

        // undo clears live_align automatically
        tab.set_live_align(140, 140, Some(actual_bytes));
        assert!(tab.undo().is_some());
        assert!(tab.live_align.is_none());

        // redo clears live_align automatically
        tab.set_live_align(150, 150, Some(actual_bytes));
        assert!(tab.redo().is_some());
        assert!(tab.live_align.is_none());
    }

    #[test]
    fn app_store_live_align_auto_clears_on_rail_drawer_and_tab_switches() {
        let mut store = AppStore::new();
        let tab0 = store.open_sample("studio_demo").unwrap();
        let tab1 = store.open_sample("pixel_palette").unwrap();
        store.select_tab(tab0);
        store.open_rail_tab(ToolRailTab::Repair);

        // Staying on open Repair tab keeps live_align intact
        store.active_tab_mut().unwrap().set_live_align(256, 256, Some(1000));
        store.open_rail_tab(ToolRailTab::Repair);
        assert!(store.active_tab().unwrap().live_align.is_some());

        // Switching away via open_rail_tab clears live_align
        store.open_rail_tab(ToolRailTab::Blocks);
        assert!(store.active_tab().unwrap().live_align.is_none());

        // Collapsing Repair drawer via select_rail_tab (toggle) clears live_align
        store.open_rail_tab(ToolRailTab::Repair);
        store.active_tab_mut().unwrap().set_live_align(200, 150, Some(1000));
        store.select_rail_tab(ToolRailTab::Repair);
        assert!(!store.prefs.drawer_open);
        assert!(store.active_tab().unwrap().live_align.is_none());

        // Collapsing drawer via set_drawer_open(false) clears live_align
        store.open_rail_tab(ToolRailTab::Repair);
        store.active_tab_mut().unwrap().set_live_align(200, 150, Some(1000));
        store.set_drawer_open(false);
        assert!(store.active_tab().unwrap().live_align.is_none());

        // Switching tabs via select_tab clears previous tab's live_align
        store.open_rail_tab(ToolRailTab::Repair);
        store.active_tab_mut().unwrap().set_live_align(200, 150, Some(1000));
        store.select_tab(tab1);
        assert!(store.tabs[tab0].live_align.is_none());
        assert!(store.tabs[tab1].live_align.is_none());

        // Opening a new document clears previous tab's live_align
        store.active_tab_mut().unwrap().set_live_align(64, 64, Some(500));
        let _tab2 = store.open_sample("corrupted_demo").unwrap();
        assert!(store.tabs[tab1].live_align.is_none());
    }

    #[test]
    fn app_store_commit_live_align_to_ihdr_updates_dims_crc_undo_and_clears_state() {
        let mut store = AppStore::new();
        store.open_sample("corrupted_demo").unwrap();
        store.open_rail_tab(ToolRailTab::Repair);

        // Returns false when live_align is inactive
        assert!(!store.commit_live_align_to_ihdr());

        // corrupted_demo has tampered 144x256 with zeroed IHDR CRC; align to true 256x256
        let diag = diagnose_png_repair(None, &store.active_tab().unwrap().doc);
        store
            .active_tab_mut()
            .unwrap()
            .set_live_align(256, 256, diag.actual_idat_bytes);
        assert!(store.active_tab().unwrap().live_align.unwrap().exact_fit());

        assert!(store.commit_live_align_to_ihdr());

        let tab = store.active_tab().unwrap();
        assert!(tab.live_align.is_none());
        assert!(tab.can_undo());
        assert_eq!(tab.compare_mode, CompareMode::SingleModified);
        assert!(!tab.hold_original);
        let ihdr_chunk = tab.doc.first_chunk(ChunkType::IHDR).expect("canonical IHDR");
        assert!(ihdr_chunk.crc_valid);
        assert_ne!(ihdr_chunk.crc, 0);
        let ihdr = tab.doc.parse_ihdr().unwrap();
        assert_eq!((ihdr.width, ihdr.height), (256, 256));
        assert!(store
            .prefs
            .toast
            .as_ref()
            .is_some_and(|t| t.level == ToastLevel::Success && t.text.contains("256×256")));

        // Direct commit_manual_dimensions also works without active live_align
        assert!(store.commit_manual_dimensions(320, 180));
        let ihdr2 = store.active_tab().unwrap().doc.parse_ihdr().unwrap();
        assert_eq!((ihdr2.width, ihdr2.height), (320, 180));
        assert_eq!(store.active_tab().unwrap().undo_stack.len(), 2);
    }

    fn make_pixel_spotlight(id: u64) -> ActiveStegoSpotlight {
        ActiveStegoSpotlight {
            finding_id: id,
            headline_zh: "像素低位藏匿 Flag 文本".into(),
            headline_en: "Pixel Bits Hide Flag Text".into(),
            where_zh: "左上角第 1 行 (0,0) → (111,0)".into(),
            where_en: "Top-left row 1 (0,0) → (111,0)".into(),
            method_zh: "RGB 最低位 · 从左到右逐行读取".into(),
            method_en: "RGB LSB · row-major".into(),
            visual_mode: StegoOverlayVisualMode::RegionSpotlight,
            show_carved_preview: false,
            target: DeepSearchTarget::PixelRegion(lovely_png_core::PixelStegoLocation {
                image_width: 256,
                image_height: 256,
                bit_depth: 8,
                scan_order: lovely_png_core::forensics::ZstegScanOrder::Xy,
                channel_masks: [1, 1, 1, 0],
                channel_masks_high: [0; 4],
                channel_order: [0, 1, 2, 3],
                channel_count: 3,
                msb_first: true,
                start_pixel: (0, 0),
                end_pixel: (111, 0),
                bbox: (0, 0, 111, 0),
                start_bit_index: 0,
                bit_count: 336,
                pixel_count: 112,
                total_pixels: 256 * 256,
                payload_byte_len: 42,
                payload_byte_offset: 0,
            }),
        }
    }

    #[test]
    fn document_tab_stego_spotlight_lifecycle_apng_sync_and_auto_clear() {
        let doc = sample_doc("studio_demo");
        let mut tab = DocumentTab::new(1, "studio.png", None, true, doc);
        assert!(tab.stego_spotlight.is_none());

        // Setting spotlight clears conflicting live_align
        tab.set_live_align(200, 200, Some(1000));
        assert!(tab.live_align.is_some());
        tab.set_stego_spotlight(make_pixel_spotlight(1));
        assert!(tab.live_align.is_none());
        assert!(tab.stego_spotlight.is_some());

        // Mode switch & carved preview toggle work in place
        tab.set_stego_spotlight_mode(StegoOverlayVisualMode::BitPlaneXray);
        assert_eq!(
            tab.stego_spotlight.as_ref().unwrap().visual_mode,
            StegoOverlayVisualMode::BitPlaneXray
        );
        assert!(!tab.stego_spotlight.as_ref().unwrap().show_carved_preview);
        tab.toggle_stego_carved_preview();
        assert!(tab.stego_spotlight.as_ref().unwrap().show_carved_preview);

        // ApngOffsetPlot spotlight switches overlay_mode -> ApngOffsetPlot; clearing restores Normal & marks dirty
        let rev_before_plot = tab.render_revision;
        tab.set_stego_spotlight(ActiveStegoSpotlight {
            finding_id: 2,
            headline_zh: "APNG 帧偏移".into(),
            headline_en: "APNG Offsets".into(),
            where_zh: "563 帧".into(),
            where_en: "563 frames".into(),
            method_zh: "fcTL (x,y)".into(),
            method_en: "fcTL (x,y)".into(),
            visual_mode: StegoOverlayVisualMode::RegionSpotlight,
            show_carved_preview: false,
            target: DeepSearchTarget::ApngOffsetPlot {
                frame_count: 563,
                min_x: 0,
                min_y: 0,
                max_x: 342,
                max_y: 52,
            },
        });
        assert_eq!(tab.overlay_mode, CanvasOverlayMode::ApngOffsetPlot);
        assert!(tab.render_revision > rev_before_plot);

        let rev_before_clear = tab.render_revision;
        tab.clear_stego_spotlight();
        assert!(tab.stego_spotlight.is_none());
        assert_eq!(tab.overlay_mode, CanvasOverlayMode::Normal);
        assert!(tab.render_revision > rev_before_clear);

        // ApngFlashFrames jumps apng_frame_index to first outlier & pauses playback
        tab.apng_playing = true;
        tab.apng_frame_index = 0;
        tab.set_stego_spotlight(ActiveStegoSpotlight {
            finding_id: 3,
            headline_zh: "闪现帧".into(),
            headline_en: "Flash Frames".into(),
            where_zh: "#9, #17".into(),
            where_en: "#9, #17".into(),
            method_zh: "1ms".into(),
            method_en: "1ms".into(),
            visual_mode: StegoOverlayVisualMode::RegionSpotlight,
            show_carved_preview: false,
            target: DeepSearchTarget::ApngFlashFrames {
                frame_indices: vec![8, 16, 35, 39],
                normal_delay_ms: 20,
                outlier_delay_ms: vec![(8, 1), (16, 1), (35, 1), (39, 1)],
            },
        });
        assert_eq!(tab.apng_frame_index, 8);
        assert!(!tab.apng_playing);

        // push_edit, undo, redo, apply_live_doc all auto-clear stego_spotlight
        let mut edited = tab.doc.clone();
        let text_id = edited.first_chunk(ChunkType::TEXT).unwrap().id;
        edited.remove_chunk(text_id).unwrap();
        tab.push_edit("Remove tEXt", edited.clone());
        assert!(tab.stego_spotlight.is_none());

        tab.set_stego_spotlight(make_pixel_spotlight(4));
        assert!(tab.undo().is_some());
        assert!(tab.stego_spotlight.is_none());

        tab.set_stego_spotlight(make_pixel_spotlight(5));
        assert!(tab.redo().is_some());
        assert!(tab.stego_spotlight.is_none());

        tab.set_stego_spotlight(make_pixel_spotlight(6));
        tab.apply_live_doc(tab.original_doc.clone());
        assert!(tab.stego_spotlight.is_none());
    }

    #[test]
    fn app_store_stego_spotlight_auto_clears_on_rail_drawer_and_tab_switches() {
        let mut store = AppStore::new();
        let tab0 = store.open_sample("forensics_lab").unwrap();
        let tab1 = store.open_sample("studio_demo").unwrap();
        store.select_tab(tab0);
        store.open_rail_tab(ToolRailTab::Forensics);

        // Staying inside Forensics keeps stego_spotlight intact
        store
            .active_tab_mut()
            .unwrap()
            .set_stego_spotlight(make_pixel_spotlight(1));
        store.open_rail_tab(ToolRailTab::Forensics);
        assert!(store.active_tab().unwrap().stego_spotlight.is_some());

        // Switching away to another rail tab clears stego_spotlight
        store.open_rail_tab(ToolRailTab::Blocks);
        assert!(store.active_tab().unwrap().stego_spotlight.is_none());

        // Re-clicking active Forensics tab collapses drawer & clears stego_spotlight
        store.open_rail_tab(ToolRailTab::Forensics);
        store
            .active_tab_mut()
            .unwrap()
            .set_stego_spotlight(make_pixel_spotlight(2));
        store.select_rail_tab(ToolRailTab::Forensics);
        assert!(!store.prefs.drawer_open);
        assert!(store.active_tab().unwrap().stego_spotlight.is_none());

        // Collapsing drawer via set_drawer_open(false) clears stego_spotlight
        store.open_rail_tab(ToolRailTab::Forensics);
        store
            .active_tab_mut()
            .unwrap()
            .set_stego_spotlight(make_pixel_spotlight(3));
        store.set_drawer_open(false);
        assert!(store.active_tab().unwrap().stego_spotlight.is_none());

        // Switching tabs preserves each tab's own stego_spotlight (Bug #6 fix)
        store.open_rail_tab(ToolRailTab::Forensics);
        store
            .active_tab_mut()
            .unwrap()
            .set_stego_spotlight(make_pixel_spotlight(4));
        store.select_tab(tab1);
        assert_eq!(
            store.tabs[tab0].stego_spotlight.as_ref().map(|s| s.finding_id),
            Some(4)
        );
        assert!(store.tabs[tab1].stego_spotlight.is_none());

        // Opening a new document preserves the previous tab's stego_spotlight (Bug #6 fix)
        store
            .active_tab_mut()
            .unwrap()
            .set_stego_spotlight(make_pixel_spotlight(5));
        let _tab2 = store.open_sample("pixel_palette").unwrap();
        assert_eq!(
            store.tabs[tab1].stego_spotlight.as_ref().map(|s| s.finding_id),
            Some(5)
        );
    }

    #[test]
    fn per_tab_deep_search_cache_and_spotlight_survive_open_extracted_png_and_tab_switches() {
        let mut store = AppStore::new();
        let tab0 = store.open_sample("forensics_lab").unwrap();
        store.open_rail_tab(ToolRailTab::Forensics);

        let report = lovely_png_core::run_deep_search(&store.tabs[tab0].doc, None);
        let mut expanded = HashSet::new();
        expanded.insert(42);
        {
            let t0 = &mut store.tabs[tab0];
            t0.deep_search_cache = Some(DeepSearchTabCache {
                doc_fingerprint: 0xDEAD_BEEF,
                has_decoded_image: false,
                report,
                expanded_proof_ids: expanded,
                stride_noise_expanded: true,
            });
            t0.set_stego_spotlight(make_pixel_spotlight(42));
        }

        // Open a carved/extracted PNG in a new tab -> switches active tab to tab1
        let carved_bytes = sample_doc("pixel_palette").to_bytes();
        let tab1 = store
            .open_extracted_png("carved_hidden.png", &carved_bytes)
            .expect("extracted PNG should open");
        assert_eq!(store.active_tab, Some(tab1));
        assert!(store.tabs[tab1].deep_search_cache.is_none());
        assert!(store.tabs[tab1].stego_spotlight.is_none());

        // Switch back to original tab -> Deep Search cache, expanded proofs, and spotlight are 100% intact
        store.select_tab(tab0);
        let t0 = store.active_tab().unwrap();
        let cache = t0
            .deep_search_cache
            .as_ref()
            .expect("deep_search_cache must survive open_extracted_png + select_tab");
        assert_eq!(cache.doc_fingerprint, 0xDEAD_BEEF);
        assert!(cache.expanded_proof_ids.contains(&42));
        assert!(cache.stride_noise_expanded);
        assert_eq!(t0.stego_spotlight.as_ref().map(|s| s.finding_id), Some(42));

        // Switching rail tab away from Forensics clears stego_spotlight WITHOUT clearing deep_search_cache
        store.open_rail_tab(ToolRailTab::Blocks);
        let t0_after_rail = store.active_tab().unwrap();
        assert!(t0_after_rail.stego_spotlight.is_none());
        assert!(
            t0_after_rail.deep_search_cache.is_some(),
            "deep_search_cache must persist when leaving Forensics rail tab"
        );

        // Mutating the tab invalidates deep_search_cache, custom_lsb_result, stego_spotlight,
        // and prunes selected_chunk_ids against surviving chunks
        let text_id = store.tabs[tab0].doc.first_chunk(ChunkType::TEXT).unwrap().id;
        let ihdr_id = store.tabs[tab0].doc.first_chunk(ChunkType::IHDR).unwrap().id;
        let tiny_img = RgbaImageBuffer {
            width: 1,
            height: 1,
            pixels: vec![1, 2, 3, 255],
        };
        let lsb_res = lovely_png_core::forensics::extract_custom_lsb(
            &tiny_img,
            &store.tabs[tab0].custom_lsb_config,
        );
        {
            let t0 = &mut store.tabs[tab0];
            t0.custom_lsb_result = Some(lsb_res.clone());
            t0.selected_chunk_ids.insert(ihdr_id);
            t0.selected_chunk_ids.insert(text_id);
            t0.set_stego_spotlight(make_pixel_spotlight(99));
        }

        let mut edited_doc = store.tabs[tab0].doc.clone();
        edited_doc.remove_chunk(text_id).unwrap();
        store.tabs[tab0].push_edit("Remove tEXt", edited_doc);
        assert!(store.tabs[tab0].deep_search_cache.is_none());
        assert!(store.tabs[tab0].custom_lsb_result.is_none());
        assert!(store.tabs[tab0].stego_spotlight.is_none());
        assert!(store.tabs[tab0].selected_chunk_ids.contains(&ihdr_id));
        assert!(!store.tabs[tab0].selected_chunk_ids.contains(&text_id));

        // Repopulate caches, then verify undo & redo also invalidate them
        let report2 = lovely_png_core::run_deep_search(&store.tabs[tab0].doc, None);
        store.tabs[tab0].deep_search_cache = Some(DeepSearchTabCache {
            doc_fingerprint: 1,
            has_decoded_image: false,
            report: report2.clone(),
            expanded_proof_ids: HashSet::new(),
            stride_noise_expanded: false,
        });
        store.tabs[tab0].custom_lsb_result = Some(lsb_res.clone());
        assert!(store.tabs[tab0].undo().is_some());
        assert!(store.tabs[tab0].deep_search_cache.is_none());
        assert!(store.tabs[tab0].custom_lsb_result.is_none());

        store.tabs[tab0].deep_search_cache = Some(DeepSearchTabCache {
            doc_fingerprint: 2,
            has_decoded_image: false,
            report: report2,
            expanded_proof_ids: HashSet::new(),
            stride_noise_expanded: false,
        });
        store.tabs[tab0].custom_lsb_result = Some(lsb_res);
        assert!(store.tabs[tab0].redo().is_some());
        assert!(store.tabs[tab0].deep_search_cache.is_none());
        assert!(store.tabs[tab0].custom_lsb_result.is_none());
    }

    #[test]
    fn tool_rail_three_group_ia_partitions_all_tabs() {
        assert_eq!(
            ToolRailTab::STRUCTURE_TABS,
            &[ToolRailTab::Blocks, ToolRailTab::Privacy]
        );
        assert_eq!(
            ToolRailTab::IMAGE_TABS,
            &[ToolRailTab::Palette, ToolRailTab::Optimize]
        );
        assert_eq!(
            ToolRailTab::ANALYSIS_TABS,
            &[
                ToolRailTab::Forensics,
                ToolRailTab::AiDetect,
                ToolRailTab::Repair,
            ]
        );
        assert_eq!(ToolRailTab::AiDetect.group(), ToolRailGroup::Analysis);
        for &t in ToolRailTab::STRUCTURE_TABS {
            assert_eq!(t.group(), ToolRailGroup::Structure);
        }
        for &t in ToolRailTab::IMAGE_TABS {
            assert_eq!(t.group(), ToolRailGroup::Image);
        }
        for &t in ToolRailTab::ANALYSIS_TABS {
            assert_eq!(t.group(), ToolRailGroup::Analysis);
        }
        let grouped_total = ToolRailTab::STRUCTURE_TABS.len()
            + ToolRailTab::IMAGE_TABS.len()
            + ToolRailTab::ANALYSIS_TABS.len();
        assert_eq!(grouped_total, ToolRailTab::ALL.len());
    }

    #[test]
    fn chunk_editor_and_scanline_modals_enforce_mutual_exclusion_and_navigation() {
        let mut store = AppStore::new();
        let tab0 = store.open_sample("studio_demo").unwrap();
        let tab1 = store.open_sample("pixel_palette").unwrap();
        store.select_tab(tab0);

        let chunk0 = store.tabs[tab0].doc.chunks[0].id;
        let chunk1 = store.tabs[tab0].doc.chunks[1].id;
        let chunk2 = store.tabs[tab0].doc.chunks[2].id;

        // Open chunk editor modal while settings & scanline modal are open -> enforces mutual exclusion
        store.prefs.settings_open = true;
        store.prefs.scanline_modal_open = true;
        store.open_chunk_editor_modal(chunk0, ChunkEditorModalTab::Structured);
        assert!(!store.prefs.settings_open);
        assert!(!store.prefs.scanline_modal_open);
        assert_eq!(store.active_tab().unwrap().selected_chunk_id, Some(chunk0));
        assert_eq!(
            store.prefs.chunk_editor_modal,
            Some(ChunkEditorModalState {
                chunk_id: chunk0,
                tab: ChunkEditorModalTab::Structured,
                hex_page_offset: 0,
                hex_search_query: String::new(),
            })
        );

        // open_chunk_hex_at resolves chunk_index & aligns 512-byte page offset
        store.prefs.settings_open = true;
        store.prefs.scanline_modal_open = true;
        store.open_chunk_hex_at(1, 1040); // 1040 / 512 == 2 -> 1024
        assert!(!store.prefs.settings_open);
        assert!(!store.prefs.scanline_modal_open);
        assert_eq!(store.active_tab().unwrap().selected_chunk_id, Some(chunk1));
        assert_eq!(
            store.prefs.chunk_editor_modal,
            Some(ChunkEditorModalState {
                chunk_id: chunk1,
                tab: ChunkEditorModalTab::Hex,
                hex_page_offset: 1024,
                hex_search_query: String::new(),
            })
        );

        // step_chunk_editor_modal advances chunk, keeps modal open, resets hex_page_offset = 0
        store.step_chunk_editor_modal(1);
        assert_eq!(store.active_tab().unwrap().selected_chunk_id, Some(chunk2));
        assert_eq!(
            store.prefs.chunk_editor_modal.as_ref().map(|m| (m.chunk_id, m.hex_page_offset, m.tab)),
            Some((chunk2, 0, ChunkEditorModalTab::Hex))
        );

        // Stepping past index 0 clamps cleanly at chunk0
        store.step_chunk_editor_modal(-99);
        assert_eq!(store.active_tab().unwrap().selected_chunk_id, Some(chunk0));
        assert_eq!(
            store.prefs.chunk_editor_modal.as_ref().map(|m| m.chunk_id),
            Some(chunk0)
        );

        // open_scanline_modal closes settings_open and chunk_editor_modal
        store.prefs.settings_open = true;
        store.open_scanline_modal();
        assert!(!store.prefs.settings_open);
        assert!(store.prefs.chunk_editor_modal.is_none());
        assert!(store.prefs.scanline_modal_open);

        store.close_scanline_modal();
        assert!(!store.prefs.scanline_modal_open);

        // Switching tabs closes chunk_editor_modal cleanly even when numeric ChunkId exists in new tab
        store.open_chunk_editor_modal(chunk0, ChunkEditorModalTab::Structured);
        assert!(store.prefs.chunk_editor_modal.is_some());
        store.select_tab(tab1);
        assert!(store.prefs.chunk_editor_modal.is_none());

        // close_chunk_editor_modal closes modal directly
        let t1_chunk0 = store.tabs[tab1].doc.chunks[0].id;
        store.open_chunk_editor_modal(t1_chunk0, ChunkEditorModalTab::Hex);
        assert!(store.prefs.chunk_editor_modal.is_some());
        store.close_chunk_editor_modal();
        assert!(store.prefs.chunk_editor_modal.is_none());
    }

    #[test]
    fn persisted_prefs_hydration_roundtrip_and_new_tab_safety_mode() {
        let mut store = AppStore::new();
        assert!(!store.prefs.settings_open);
        assert!(store.prefs.auto_check_updates);
        assert!(!store.prefs.check_prereleases);
        assert_eq!(store.prefs.default_safety_mode, EditSafetyMode::Guided);
        assert_eq!(store.prefs.update_state, UpdateState::Idle);

        let persisted = PersistedSettings {
            theme: "dark".to_string(),
            lang: "en".to_string(),
            safety_mode: "free".to_string(),
            auto_check_updates: false,
            check_prereleases: true,
            ai_model_preset: "smogy_int8".to_string(),
            ai_use_cn_mirror: true,
            ai_tta_enabled: false,
            ai_backend: onnx_ai::InferenceBackend::Cuda,
            ai_custom_model_path: Some(r"C:\onnx\custom.onnx".to_string()),
            ai_custom_logit_index: 1,
        };
        store.prefs.apply_persisted_settings(&persisted);

        assert_eq!(store.prefs.theme_mode, ThemeMode::Dark);
        assert!((store.prefs.theme_progress - 1.0).abs() < f32::EPSILON);
        assert_eq!(store.prefs.lang, Lang::En);
        assert_eq!(
            store.prefs.default_safety_mode,
            EditSafetyMode::FreeExperiment
        );
        assert!(!store.prefs.auto_check_updates);
        assert!(store.prefs.check_prereleases);
        assert_eq!(store.prefs.ai_model_preset, AiModelPreset::SmogyInt8);
        assert!(store.prefs.ai_use_cn_mirror);
        assert!(!store.prefs.ai_tta_enabled);
        assert_eq!(
            store.prefs.ai_custom_model_path,
            Some(PathBuf::from(r"C:\onnx\custom.onnx"))
        );
        assert_eq!(store.prefs.ai_custom_logit_index, 1);
        assert_eq!(
            store.prefs.ai_neural_config_key(),
            r"smogy_int8|C:\onnx\custom.onnx|1|false|CUDA"
        );
        assert_eq!(store.prefs.to_persisted_settings(), persisted);

        // Newly opened tabs inherit `prefs.default_safety_mode`.
        let tab_idx = store.open_sample("studio_demo").unwrap();
        assert_eq!(
            store.tabs[tab_idx].safety_mode,
            EditSafetyMode::FreeExperiment
        );

        // Switching back to Light + Zh + Guided snaps `theme_progress` to 0.0.
        let light_persisted = PersistedSettings {
            theme: "light".to_string(),
            lang: "zh".to_string(),
            safety_mode: "guided".to_string(),
            auto_check_updates: true,
            check_prereleases: false,
            ..PersistedSettings::default()
        };
        store.prefs.apply_persisted_settings(&light_persisted);
        assert_eq!(store.prefs.theme_mode, ThemeMode::Light);
        assert!(store.prefs.theme_progress.abs() < f32::EPSILON);
        assert_eq!(store.prefs.lang, Lang::Zh);
        assert_eq!(store.prefs.default_safety_mode, EditSafetyMode::Guided);
        assert_eq!(store.prefs.ai_model_preset, AiModelPreset::DistilledInt8);
        assert!(!store.prefs.ai_use_cn_mirror);
        assert!(store.prefs.ai_tta_enabled);
        assert_eq!(store.prefs.ai_custom_model_path, None);
        assert_eq!(store.prefs.ai_custom_logit_index, 0);

        let tab_idx2 = store.open_sample("pixel_palette").unwrap();
        assert_eq!(store.tabs[tab_idx2].safety_mode, EditSafetyMode::Guided);
    }

    #[test]
    fn update_state_actionable_and_busy_helpers() {
        let sample_release = ReleaseInfo {
            tag_name: "v0.0.2".to_string(),
            version: "0.0.2".to_string(),
            name: "LovelyPNG 0.0.2".to_string(),
            body: "Release notes".to_string(),
            html_url: "https://github.com/Tokeii0/LovelyPNG/releases/tag/v0.0.2".to_string(),
            published_at: "2026-12-09T00:00:00Z".to_string(),
            prerelease: false,
            windows_asset: None,
        };

        assert!(!UpdateState::Idle.has_actionable_update());
        assert!(!UpdateState::Idle.is_busy());

        assert!(UpdateState::Checking.is_busy());
        assert!(!UpdateState::Checking.has_actionable_update());

        let up_to_date = UpdateState::UpToDate {
            current: "0.0.1".to_string(),
            release: sample_release.clone(),
        };
        assert!(!up_to_date.has_actionable_update());
        assert!(!up_to_date.is_busy());

        let no_rel = UpdateState::NoReleasesYet {
            current: "0.0.1".to_string(),
        };
        assert!(!no_rel.has_actionable_update());

        let avail = UpdateState::Available {
            current: "0.0.1".to_string(),
            release: sample_release.clone(),
        };
        assert!(avail.has_actionable_update());
        assert!(!avail.is_busy());

        let downloading = UpdateState::Downloading {
            release: sample_release.clone(),
            downloaded_bytes: 512,
            total_bytes: Some(1024),
        };
        assert!(downloading.is_busy());
        assert!(!downloading.has_actionable_update());

        let ready = UpdateState::ReadyToInstall {
            release: sample_release,
            downloaded_path: PathBuf::from("LovelyPNG.exe"),
        };
        assert!(ready.has_actionable_update());
        assert!(!ready.is_busy());

        let err = UpdateState::Error("network error".to_string());
        assert!(!err.has_actionable_update());
        assert!(!err.is_busy());
    }

    #[test]
    fn ai_detect_cache_persists_across_tab_and_rail_switches_and_invalidates_on_edits() {
        let mut store = AppStore::new();
        let tab0 = store.open_sample("ai_artwork").unwrap();
        store.open_rail_tab(ToolRailTab::AiDetect);

        let report = lovely_png_core::detect_ai_image(&store.tabs[tab0].doc, None);
        store.tabs[tab0].ai_detect_cache = Some(AiDetectTabCache::new(
            0xA1_DE7EC7,
            false,
            report.clone(),
            true,
            true,
        ));

        // Opening another tab / extracted PNG and switching back preserves ai_detect_cache
        let other_bytes = sample_doc("studio_demo").to_bytes();
        let tab1 = store
            .open_extracted_png("other.png", &other_bytes)
            .expect("extracted PNG should open");
        assert!(store.tabs[tab1].ai_detect_cache.is_none());

        store.select_tab(tab0);
        let cache = store.tabs[tab0]
            .ai_detect_cache
            .as_ref()
            .expect("ai_detect_cache must survive tab switches and open_extracted_png");
        assert_eq!(cache.doc_fingerprint, 0xA1_DE7EC7);
        assert!(cache.details_expanded);
        assert!(cache.strip_stealth_alpha);

        // Switching rail tabs and collapsing the drawer preserves ai_detect_cache
        store.open_rail_tab(ToolRailTab::Blocks);
        assert!(store.tabs[tab0].ai_detect_cache.is_some());
        store.set_drawer_open(false);
        assert!(store.tabs[tab0].ai_detect_cache.is_some());
        store.select_rail_tab(ToolRailTab::AiDetect);
        assert!(store.tabs[tab0].ai_detect_cache.is_some());

        // push_edit invalidates ai_detect_cache
        let text_id = store.tabs[tab0]
            .doc
            .first_chunk(ChunkType::TEXT)
            .expect("ai_artwork should contain a tEXt chunk")
            .id;
        let mut edited = store.tabs[tab0].doc.clone();
        edited.remove_chunk(text_id).unwrap();
        store.tabs[tab0].push_edit("Remove AI metadata", edited);
        assert!(store.tabs[tab0].ai_detect_cache.is_none());

        // undo invalidates ai_detect_cache
        store.tabs[tab0].ai_detect_cache = Some(AiDetectTabCache::new(
            1,
            false,
            report.clone(),
            false,
            false,
        ));
        assert!(store.tabs[tab0].undo().is_some());
        assert!(store.tabs[tab0].ai_detect_cache.is_none());

        // redo invalidates ai_detect_cache
        store.tabs[tab0].ai_detect_cache = Some(AiDetectTabCache::new(
            2,
            false,
            report.clone(),
            false,
            false,
        ));
        assert!(store.tabs[tab0].redo().is_some());
        assert!(store.tabs[tab0].ai_detect_cache.is_none());

        // apply_live_doc invalidates ai_detect_cache
        store.tabs[tab0].ai_detect_cache = Some(AiDetectTabCache::new(
            3,
            false,
            report,
            false,
            false,
        ));
        let orig = store.tabs[tab0].original_doc.clone();
        store.tabs[tab0].apply_live_doc(orig);
        assert!(store.tabs[tab0].ai_detect_cache.is_none());
    }

    #[test]
    fn ai_visual_overlay_auto_resets_when_leaving_ai_detect_or_collapsing_drawer() {
        let mut store = AppStore::new();
        let tab0 = store.open_sample("ai_artwork").unwrap();
        store.open_rail_tab(ToolRailTab::AiDetect);

        let report = lovely_png_core::detect_ai_image(&store.tabs[tab0].doc, None);
        store.tabs[tab0].ai_detect_cache = Some(AiDetectTabCache::new(
            42,
            true,
            report,
            false,
            false,
        ));

        // Staying on open AiDetect tab keeps AiVisual overlay intact
        store.tabs[tab0].overlay_mode =
            CanvasOverlayMode::AiVisual(AiCanvasVisualMode::PatchHeatmap);
        let rev0 = store.tabs[tab0].render_revision;
        store.open_rail_tab(ToolRailTab::AiDetect);
        assert_eq!(
            store.tabs[tab0].overlay_mode,
            CanvasOverlayMode::AiVisual(AiCanvasVisualMode::PatchHeatmap)
        );
        assert_eq!(store.tabs[tab0].render_revision, rev0);

        // Switching away via open_rail_tab resets AiVisual -> Normal, bumps render_revision, keeps cache
        store.open_rail_tab(ToolRailTab::Forensics);
        assert_eq!(store.tabs[tab0].overlay_mode, CanvasOverlayMode::Normal);
        assert!(store.tabs[tab0].render_revision > rev0);
        assert!(store.tabs[tab0].ai_detect_cache.is_some());

        // Switching away via select_rail_tab (toggling AiDetect closed) resets AiVisual -> Normal
        store.open_rail_tab(ToolRailTab::AiDetect);
        store.tabs[tab0].overlay_mode =
            CanvasOverlayMode::AiVisual(AiCanvasVisualMode::NoiseResidual);
        let rev1 = store.tabs[tab0].render_revision;
        store.select_rail_tab(ToolRailTab::AiDetect);
        assert!(!store.prefs.drawer_open);
        assert_eq!(store.tabs[tab0].overlay_mode, CanvasOverlayMode::Normal);
        assert!(store.tabs[tab0].render_revision > rev1);
        assert!(store.tabs[tab0].ai_detect_cache.is_some());

        // Switching to a different tab via select_rail_tab resets AiVisual -> Normal
        store.open_rail_tab(ToolRailTab::AiDetect);
        store.tabs[tab0].overlay_mode =
            CanvasOverlayMode::AiVisual(AiCanvasVisualMode::FftSpectrum);
        let rev2 = store.tabs[tab0].render_revision;
        store.select_rail_tab(ToolRailTab::Blocks);
        assert_eq!(store.tabs[tab0].overlay_mode, CanvasOverlayMode::Normal);
        assert!(store.tabs[tab0].render_revision > rev2);
        assert!(store.tabs[tab0].ai_detect_cache.is_some());

        // Collapsing drawer via set_drawer_open(false) resets AiVisual -> Normal
        store.open_rail_tab(ToolRailTab::AiDetect);
        store.tabs[tab0].overlay_mode =
            CanvasOverlayMode::AiVisual(AiCanvasVisualMode::PatchHeatmap);
        let rev3 = store.tabs[tab0].render_revision;
        store.set_drawer_open(false);
        assert_eq!(store.tabs[tab0].overlay_mode, CanvasOverlayMode::Normal);
        assert!(store.tabs[tab0].render_revision > rev3);
        assert!(store.tabs[tab0].ai_detect_cache.is_some());

        // Non-AiVisual overlay modes are NOT disturbed when leaving AiDetect
        store.open_rail_tab(ToolRailTab::AiDetect);
        store.tabs[tab0].overlay_mode = CanvasOverlayMode::LsbHighlight;
        let rev4 = store.tabs[tab0].render_revision;
        store.open_rail_tab(ToolRailTab::Blocks);
        assert_eq!(
            store.tabs[tab0].overlay_mode,
            CanvasOverlayMode::LsbHighlight
        );
        assert_eq!(store.tabs[tab0].render_revision, rev4);
    }

    #[test]
    fn similarity_modal_enforces_mutual_exclusion_with_other_modals() {
        let mut store = AppStore::new();
        let tab0 = store.open_sample("studio_demo").unwrap();
        let chunk0 = store.tabs[tab0].doc.chunks[0].id;
        assert!(!store.prefs.similarity_modal_open);

        // open_similarity_modal closes settings, chunk editor, and scanline modals
        store.prefs.settings_open = true;
        store.open_chunk_editor_modal(chunk0, ChunkEditorModalTab::Structured);
        store.prefs.settings_open = true;
        store.prefs.scanline_modal_open = true;
        store.open_similarity_modal();
        assert!(store.prefs.similarity_modal_open);
        assert!(!store.prefs.settings_open);
        assert!(store.prefs.chunk_editor_modal.is_none());
        assert!(!store.prefs.scanline_modal_open);

        // open_chunk_editor_modal closes similarity_modal_open
        store.open_chunk_editor_modal(chunk0, ChunkEditorModalTab::Hex);
        assert!(!store.prefs.similarity_modal_open);
        assert!(store.prefs.chunk_editor_modal.is_some());

        // open_chunk_hex_at closes similarity_modal_open
        store.open_similarity_modal();
        assert!(store.prefs.similarity_modal_open);
        store.open_chunk_hex_at(0, 0);
        assert!(!store.prefs.similarity_modal_open);
        assert!(store.prefs.chunk_editor_modal.is_some());

        // open_scanline_modal closes similarity_modal_open
        store.open_similarity_modal();
        assert!(store.prefs.similarity_modal_open);
        store.open_scanline_modal();
        assert!(!store.prefs.similarity_modal_open);
        assert!(store.prefs.scanline_modal_open);

        // jump_to_chunk_in_expert closes similarity_modal_open (both present and absent chunks)
        store.open_similarity_modal();
        assert!(store.prefs.similarity_modal_open);
        store.jump_to_chunk_in_expert(ChunkType::GAMA, ExpertInspectorTab::Structured);
        assert!(!store.prefs.similarity_modal_open);

        store.open_similarity_modal();
        assert!(store.prefs.similarity_modal_open);
        store.jump_to_chunk_in_expert(ChunkType(*b"zZZz"), ExpertInspectorTab::Structured);
        assert!(!store.prefs.similarity_modal_open);

        // jump_to_chunk_id_in_expert closes similarity_modal_open
        store.open_similarity_modal();
        assert!(store.prefs.similarity_modal_open);
        store.jump_to_chunk_id_in_expert(chunk0, ExpertInspectorTab::Hex);
        assert!(!store.prefs.similarity_modal_open);

        // close_similarity_modal closes cleanly
        store.open_similarity_modal();
        assert!(store.prefs.similarity_modal_open);
        store.close_similarity_modal();
        assert!(!store.prefs.similarity_modal_open);
    }

    #[test]
    fn decode_comparison_image_bytes_supports_png_bmp_jpeg_and_enforces_pixel_cap() {
        // 1. PNG fast path via lovely-png-core
        let png_bytes = sample_doc("studio_demo").to_bytes();
        let decoded_png = AppStore::decode_comparison_image_bytes(&png_bytes)
            .expect("valid PNG bytes should decode");
        assert!(decoded_png.width > 0 && decoded_png.height > 0);
        assert_eq!(
            decoded_png.pixels.len(),
            (decoded_png.width as usize) * (decoded_png.height as usize) * 4
        );

        // 2. BMP fallback path via image crate (exact pixel match)
        let mut src_rgb = image::RgbImage::new(4, 3);
        for y in 0..3 {
            for x in 0..4 {
                src_rgb.put_pixel(x, y, image::Rgb([(x * 60) as u8, (y * 80) as u8, 200]));
            }
        }
        let mut bmp_bytes = Vec::new();
        image::DynamicImage::ImageRgb8(src_rgb.clone())
            .write_to(&mut std::io::Cursor::new(&mut bmp_bytes), image::ImageFormat::Bmp)
            .expect("encode BMP");
        let decoded_bmp = AppStore::decode_comparison_image_bytes(&bmp_bytes)
            .expect("valid BMP bytes should decode");
        assert_eq!((decoded_bmp.width, decoded_bmp.height), (4, 3));
        assert_eq!(decoded_bmp.get_pixel(2, 1), Some([120, 80, 200, 255]));

        // 3. JPEG fallback path via image crate
        let mut jpeg_bytes = Vec::new();
        image::DynamicImage::ImageRgb8(src_rgb)
            .write_to(
                &mut std::io::Cursor::new(&mut jpeg_bytes),
                image::ImageFormat::Jpeg,
            )
            .expect("encode JPEG");
        let decoded_jpeg = AppStore::decode_comparison_image_bytes(&jpeg_bytes)
            .expect("valid JPEG bytes should decode");
        assert_eq!((decoded_jpeg.width, decoded_jpeg.height), (4, 3));
        assert_eq!(decoded_jpeg.pixels.len(), 4 * 3 * 4);

        // 4. Empty and corrupt inputs fail cleanly
        assert!(AppStore::decode_comparison_image_bytes(&[]).is_err());
        assert!(AppStore::decode_comparison_image_bytes(b"not an image").is_err());

        // 5. >64M-pixel PNG IHDR is rejected immediately without allocating
        let mut huge_doc = sample_doc("studio_demo");
        let ihdr_id = huge_doc.first_chunk(ChunkType::IHDR).unwrap().id;
        let ihdr_chunk = huge_doc.chunk_by_id_mut(ihdr_id).unwrap();
        ihdr_chunk.data[0..4].copy_from_slice(&10_000u32.to_be_bytes());
        ihdr_chunk.data[4..8].copy_from_slice(&10_000u32.to_be_bytes());
        huge_doc.recalc_chunk_crc(ihdr_id).unwrap();
        let huge_png_bytes = huge_doc.to_bytes();
        let err = AppStore::decode_comparison_image_bytes(&huge_png_bytes)
            .expect_err("100M-pixel image must be rejected by 64M-pixel cap");
        assert!(err.contains("64M"));
    }

    #[test]
    fn apply_and_clear_compare_external_queues_stale_textures_and_invalidates_summary() {
        let mut store = AppStore::new();
        let tab0 = store.open_sample("studio_demo").unwrap();
        assert_eq!(
            store.tabs[tab0].similarity_align_mode,
            SimilarityAlignMode::ResizeToA
        );
        assert!(store.tabs[tab0].compare_similarity_summary.is_none());

        let buf_a = RgbaImageBuffer {
            width: 8,
            height: 8,
            pixels: [120, 140, 160, 255].repeat(64),
        };
        let mut buf_b1 = buf_a.clone();
        buf_b1.pixels[0] = 250;
        let report1 = lovely_png_core::similarity::compute_image_similarity(
            &buf_a,
            &buf_b1,
            SimilarityAlignMode::ResizeToA,
        );
        let summary1 = CompareSimilaritySummary::from_report("candidate_b1.png", &report1);
        assert_eq!(summary1.name_b, "candidate_b1.png");
        assert_eq!(summary1.overall_score, report1.overall_score);
        assert_eq!(summary1.ssim_pct, report1.ssim_pct);
        assert_eq!(summary1.phash_similarity_pct, report1.phash_similarity_pct);
        assert_eq!(summary1.verdict, report1.verdict);
        assert!(summary1.dims_matched);

        // Enter DiffHeatmap while a competing overlay is active and similarity modal is open
        store.open_similarity_modal();
        store.tabs[tab0].overlay_mode = CanvasOverlayMode::FilterHeatmap;
        store.tabs[tab0].hold_original = true;
        let rev0 = store.tabs[tab0].render_revision;

        store.apply_compare_external_to_canvas(
            "candidate_b1.png".to_string(),
            buf_b1,
            summary1.clone(),
            CompareMode::DiffHeatmap,
        );

        assert!(!store.prefs.similarity_modal_open);
        {
            let tab = &store.tabs[tab0];
            assert_eq!(
                tab.compare_external.as_ref().map(|(n, _, _)| n.as_str()),
                Some("candidate_b1.png")
            );
            assert_eq!(tab.compare_similarity_summary.as_ref(), Some(&summary1));
            assert_eq!(tab.compare_mode, CompareMode::DiffHeatmap);
            assert_eq!(tab.overlay_mode, CanvasOverlayMode::Normal);
            assert!(!tab.hold_original);
            assert!(tab.render_revision > rev0);
            assert!(tab.stale_images.is_empty());
        }

        // Replacing with a second external image queues the old Arc<RenderImage> onto stale_images
        let buf_b2 = RgbaImageBuffer {
            width: 4,
            height: 4,
            pixels: [30, 60, 90, 255].repeat(16),
        };
        let report2 = lovely_png_core::similarity::compute_image_similarity(
            &buf_a,
            &buf_b2,
            SimilarityAlignMode::ResizeToA,
        );
        let summary2 = CompareSimilaritySummary::from_report("candidate_b2.jpg", &report2);
        assert!(!summary2.dims_matched);

        store.apply_compare_external_to_canvas(
            "candidate_b2.jpg".to_string(),
            buf_b2,
            summary2.clone(),
            CompareMode::Split,
        );
        {
            let tab = &store.tabs[tab0];
            assert_eq!(tab.stale_images.len(), 1);
            assert_eq!(
                tab.compare_external.as_ref().map(|(n, _, _)| n.as_str()),
                Some("candidate_b2.jpg")
            );
            assert_eq!(tab.compare_similarity_summary.as_ref(), Some(&summary2));
            assert_eq!(tab.compare_mode, CompareMode::Split);
        }

        // push_edit, undo, redo, apply_live_doc clear compare_similarity_summary while keeping compare_external alive
        let text_id = store.tabs[tab0].doc.first_chunk(ChunkType::TEXT).unwrap().id;
        let mut edited = store.tabs[tab0].doc.clone();
        edited.remove_chunk(text_id).unwrap();
        store.tabs[tab0].push_edit("Remove tEXt", edited);
        assert!(store.tabs[tab0].compare_similarity_summary.is_none());
        assert!(store.tabs[tab0].compare_external.is_some());

        store.tabs[tab0].compare_similarity_summary = Some(summary2.clone());
        assert!(store.tabs[tab0].undo().is_some());
        assert!(store.tabs[tab0].compare_similarity_summary.is_none());
        assert!(store.tabs[tab0].compare_external.is_some());

        store.tabs[tab0].compare_similarity_summary = Some(summary2.clone());
        assert!(store.tabs[tab0].redo().is_some());
        assert!(store.tabs[tab0].compare_similarity_summary.is_none());
        assert!(store.tabs[tab0].compare_external.is_some());

        store.tabs[tab0].compare_similarity_summary = Some(summary2);
        let orig = store.tabs[tab0].original_doc.clone();
        store.tabs[tab0].apply_live_doc(orig);
        assert!(store.tabs[tab0].compare_similarity_summary.is_none());
        assert!(store.tabs[tab0].compare_external.is_some());

        // clear_compare_external queues active external Arc<RenderImage> onto stale_images,
        // clears compare_external & summary, resets compare_mode = SingleModified, bumps render_revision
        let rev_before_clear = store.tabs[tab0].render_revision;
        store.tabs[tab0].clear_compare_external();
        {
            let tab = &store.tabs[tab0];
            assert_eq!(tab.stale_images.len(), 2);
            assert!(tab.compare_external.is_none());
            assert!(tab.compare_similarity_summary.is_none());
            assert_eq!(tab.compare_mode, CompareMode::SingleModified);
            assert!(tab.render_revision > rev_before_clear);
        }
    }

    #[test]
    fn detect_image_format_checks_magic_bytes_then_extension() {
        assert_eq!(
            detect_image_format(
                &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x00],
                Some(Path::new("misnamed.jpg"))
            ),
            ImageSourceFormat::Png
        );
        assert_eq!(
            detect_image_format(&[0xFF, 0xD8, 0xFF, 0xE0], Some(Path::new("misnamed.png"))),
            ImageSourceFormat::Jpeg
        );
        assert_eq!(
            detect_image_format(b"RIFF\x24\x00\x00\x00WEBPVP8 ", None),
            ImageSourceFormat::Webp
        );
        assert_eq!(
            detect_image_format(b"GIF87a\x01\x00", None),
            ImageSourceFormat::Gif
        );
        assert_eq!(
            detect_image_format(b"GIF89a\x01\x00", None),
            ImageSourceFormat::Gif
        );
        assert_eq!(
            detect_image_format(b"BM\x36\x00\x00\x00", None),
            ImageSourceFormat::Bmp
        );
        assert_eq!(
            detect_image_format(&[b'I', b'I', 0x2A, 0x00, 0x08], None),
            ImageSourceFormat::Tiff
        );
        assert_eq!(
            detect_image_format(&[b'M', b'M', 0x00, 0x2A, 0x00], None),
            ImageSourceFormat::Tiff
        );

        // Extension fallbacks when magic bytes are unknown or damaged (e.g. broken PNG header)
        assert_eq!(
            detect_image_format(b"CORRUPT_HEADER", Some(Path::new("damaged.png"))),
            ImageSourceFormat::Png
        );
        assert_eq!(
            detect_image_format(b"UNKNOWN", Some(Path::new("photo.JPEG"))),
            ImageSourceFormat::Jpeg
        );
        assert_eq!(
            detect_image_format(b"UNKNOWN", Some(Path::new("pic.webp"))),
            ImageSourceFormat::Webp
        );
        assert_eq!(
            detect_image_format(b"UNKNOWN", Some(Path::new("anim.gif"))),
            ImageSourceFormat::Gif
        );
        assert_eq!(
            detect_image_format(b"UNKNOWN", Some(Path::new("icon.bmp"))),
            ImageSourceFormat::Bmp
        );
        assert_eq!(
            detect_image_format(b"UNKNOWN", Some(Path::new("scan.tif"))),
            ImageSourceFormat::Tiff
        );
        assert_eq!(
            detect_image_format(b"UNKNOWN", Some(Path::new("archive.bin"))),
            ImageSourceFormat::Other
        );
        assert_eq!(detect_image_format(b"UNKNOWN", None), ImageSourceFormat::Other);
    }

    #[test]
    fn open_any_image_bytes_jpeg_survives_texture_refresh_and_converts_to_png() {
        let mut src_rgb = image::RgbImage::new(16, 12);
        for y in 0..12 {
            for x in 0..16 {
                src_rgb.put_pixel(
                    x,
                    y,
                    image::Rgb([(x * 15) as u8, (y * 20) as u8, 180]),
                );
            }
        }
        let mut jpeg_bytes = Vec::new();
        image::DynamicImage::ImageRgb8(src_rgb)
            .write_to(
                &mut std::io::Cursor::new(&mut jpeg_bytes),
                image::ImageFormat::Jpeg,
            )
            .expect("encode synthetic JPEG");

        let mut store = AppStore::new();
        store.prefs.active_rail_tab = ToolRailTab::Blocks;
        store.prefs.drawer_open = false;

        let jpg_idx = store
            .open_any_image_bytes(
                "photo.jpg",
                Some(PathBuf::from(r"C:\Pictures\photo.jpg")),
                &jpeg_bytes,
            )
            .expect("JPEG should open as generic image tab");

        assert_eq!(store.active_tab, Some(jpg_idx));
        assert!(!store.show_welcome_overlay);
        assert_eq!(store.prefs.active_rail_tab, ToolRailTab::AiDetect);
        assert!(store.prefs.drawer_open);
        assert!(!store.is_active_tab_damaged());

        {
            let tab = store.active_tab().expect("active JPEG tab");
            assert_eq!(tab.source_format, ImageSourceFormat::Jpeg);
            assert!(!tab.is_png());
            assert_eq!(tab.raw_source_bytes.as_deref(), Some(jpeg_bytes.as_slice()));
            assert_eq!(tab.estimated_disk_size(), jpeg_bytes.len());
            assert_eq!(tab.original_disk_size(), jpeg_bytes.len());
            assert_eq!(
                tab.mod_decode
                    .as_ref()
                    .map(|d| (d.image.width, d.image.height)),
                Some((16, 12))
            );
            assert_eq!(
                tab.orig_decode
                    .as_ref()
                    .map(|d| (d.image.width, d.image.height)),
                Some((16, 12))
            );
            assert!(tab.orig_img.is_some());
            assert!(tab.mod_img.is_some());
            assert_eq!(tab.cached_render_revision, tab.render_revision);
        }

        // CRITICAL GUARD: dirtying render_revision and running ensure_active_base_textures()
        // must NOT overwrite mod_decode/mod_img with an error on the empty placeholder PngDocument!
        store.active_tab_mut().unwrap().mark_dirty_render();
        assert!(store.active_tab().unwrap().needs_render_refresh());
        store.ensure_active_base_textures();
        {
            let tab = store.active_tab().unwrap();
            assert!(!tab.needs_render_refresh());
            assert_eq!(
                tab.mod_decode
                    .as_ref()
                    .map(|d| (d.image.width, d.image.height)),
                Some((16, 12))
            );
            assert!(tab.orig_img.is_some());
            assert!(tab.mod_img.is_some());
        }

        // Convert active JPEG tab to lossless editable PNG tab
        let png_idx = store
            .convert_active_tab_to_png()
            .expect("convert_active_tab_to_png should succeed");
        assert_ne!(png_idx, jpg_idx);
        assert_eq!(store.active_tab, Some(png_idx));
        assert_eq!(store.prefs.active_rail_tab, ToolRailTab::Blocks);
        assert!(store.prefs.drawer_open);
        assert!(store
            .prefs
            .toast
            .as_ref()
            .is_some_and(|t| t.level == ToastLevel::Success && t.text.contains("photo.png")));

        {
            let png_tab = store.active_tab().unwrap();
            assert_eq!(png_tab.title, "photo.png");
            assert_eq!(png_tab.source_format, ImageSourceFormat::Png);
            assert!(png_tab.is_png());
            assert!(png_tab.doc.signature_valid);
            let ihdr = png_tab.doc.parse_ihdr().expect("valid PNG IHDR");
            assert_eq!((ihdr.width, ihdr.height), (16, 12));
        }

        // Converting an already-PNG tab returns an error cleanly
        assert!(store.convert_active_tab_to_png().is_err());

        // PNG bytes through open_any_image_bytes delegate to open_bytes cleanly
        let png_bytes = sample_doc("studio_demo").to_bytes();
        let png2_idx = store
            .open_any_image_bytes("studio.png", None, &png_bytes)
            .expect("PNG via open_any_image_bytes");
        assert!(store.tabs[png2_idx].is_png());
        assert_eq!(store.tabs[png2_idx].source_format, ImageSourceFormat::Png);
    }

    #[test]
    fn file_context_utc_formatting_and_spoofed_extension_open_path() {
        // Pure-Rust UTC formatting across epoch, leap day, and pre-1970 dates
        assert_eq!(format_epoch_secs_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_epoch_secs_utc(1_709_164_800), "2024-02-29T00:00:00Z");
        assert_eq!(format_epoch_secs_utc(1_767_225_600), "2026-01-01T00:00:00Z");
        assert_eq!(format_epoch_secs_utc(-86_400), "1969-12-31T00:00:00Z");
        assert_eq!(
            format_system_time_utc(UNIX_EPOCH + std::time::Duration::from_secs(1_709_251_199))
                .as_deref(),
            Some("2024-02-29T23:59:59Z")
        );

        // Write a real JPEG payload with a disguised `.png` extension on disk and open via open_path
        let mut src_rgb = image::RgbImage::new(32, 32);
        for y in 0..32 {
            for x in 0..32 {
                src_rgb.put_pixel(
                    x,
                    y,
                    image::Rgb([(x * 7) as u8, (y * 7) as u8, ((x + y) * 3) as u8]),
                );
            }
        }
        let mut jpeg_bytes = Vec::new();
        image::DynamicImage::ImageRgb8(src_rgb)
            .write_to(
                &mut std::io::Cursor::new(&mut jpeg_bytes),
                image::ImageFormat::Jpeg,
            )
            .expect("encode test JPEG");

        let tmp_dir = std::env::temp_dir().join(format!(
            "lovely_png_state_test_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let spoofed_path = tmp_dir.join("disguised_photo.png");
        std::fs::write(&spoofed_path, &jpeg_bytes).expect("write spoofed temp file");

        let mut store = AppStore::new();
        let idx = store
            .open_path(&spoofed_path)
            .expect("open_path should decode spoofed JPEG-as-PNG via magic bytes");
        let _ = std::fs::remove_file(&spoofed_path);
        let _ = std::fs::remove_dir(&tmp_dir);

        let tab = &store.tabs[idx];
        assert_eq!(tab.source_format, ImageSourceFormat::Jpeg);
        assert_eq!(tab.file_context.file_name.as_deref(), Some("disguised_photo.png"));
        assert_eq!(tab.file_context.file_size, Some(jpeg_bytes.len() as u64));
        assert!(
            tab.file_context
                .os_modified_utc
                .as_deref()
                .is_some_and(|s| s.len() == 20 && s.ends_with('Z')),
            "expected ISO-8601 UTC modified timestamp, got {:?}",
            tab.file_context.os_modified_utc
        );

        let report = store
            .ensure_authenticity_report()
            .expect("authenticity report should build for spoofed JPEG");
        assert!(
            report.container.magic.spoofing_detected,
            "Pillar 1 must detect disguised .png extension containing JPEG magic bytes"
        );
    }

    #[test]
    fn ai_model_preset_persisted_settings_roundtrip_all_seven_presets() {
        let cases = [
            (AiModelPreset::Frontier2026Fp16, "frontier_2026_fp16"),
            (AiModelPreset::AiDeepfakeReal3Class, "ai_deepfake_real_3class"),
            (AiModelPreset::DistilledInt8, "distilled_int8"),
            (AiModelPreset::SmogyInt8, "smogy_int8"),
            (AiModelPreset::DeepfakeV2Int8, "deepfake_v2_int8"),
            (AiModelPreset::CommunityForensicsViT, "community_forensics_vit"),
            (AiModelPreset::Custom, "custom_onnx"),
        ];

        let mut seen_keys = HashSet::new();
        for (preset, expected_str) in cases {
            let prefs = GlobalUiPrefs {
                ai_model_preset: preset,
                ..Default::default()
            };
            let persisted = prefs.to_persisted_settings();
            assert_eq!(persisted.ai_model_preset, expected_str);

            let mut restored = GlobalUiPrefs::default();
            restored.apply_persisted_settings(&persisted);
            assert_eq!(restored.ai_model_preset, preset);

            let key = restored.ai_neural_config_key();
            assert!(key.starts_with(expected_str));
            assert!(
                seen_keys.insert(key),
                "ai_neural_config_key must be unique for preset {preset:?}"
            );
        }

        // Unknown persisted string falls back safely to DistilledInt8
        let mut fallback_prefs = GlobalUiPrefs::default();
        let mut unknown = fallback_prefs.to_persisted_settings();
        unknown.ai_model_preset = "unknown_future_model".to_string();
        fallback_prefs.apply_persisted_settings(&unknown);
        assert_eq!(fallback_prefs.ai_model_preset, AiModelPreset::DistilledInt8);
    }

    #[test]
    fn raw_ensemble_to_core_report_faceswap_and_neural_local_overlay() {
        use lovely_png_core::EnsembleRecommendationKind;

        let face_box = onnx_ai::YunetFaceBox {
            x: 16,
            y: 12,
            width: 32,
            height: 32,
            score: 0.94,
        };
        let raw = onnx_ai::RawEnsembleRunOutput {
            face_detector_used: true,
            detected_faces: vec![face_box],
            model_runs: vec![
                onnx_ai::RawBalancedModelRun {
                    preset: AiModelPreset::SmogyInt8,
                    model_id: "smogy_int8".to_string(),
                    model_name: "SMOGY AI Detector (INT8)".to_string(),
                    global_ai_prob: 0.0,
                    face_predictions: vec![onnx_ai::RawFacePrediction {
                        x: face_box.x,
                        y: face_box.y,
                        width: face_box.width,
                        height: face_box.height,
                        detect_score: face_box.score,
                        fake_prob: 0.0,
                        three_class: None,
                    }],
                    local_tiles: vec![
                        onnx_ai::RawTilePrediction {
                            x: 0,
                            y: 0,
                            width: 64,
                            height: 64,
                            is_face: true,
                            fake_prob: 0.0,
                            three_class: None,
                        },
                        onnx_ai::RawTilePrediction {
                            x: 64,
                            y: 0,
                            width: 64,
                            height: 64,
                            is_face: false,
                            fake_prob: 0.0,
                            three_class: None,
                        },
                    ],
                    face_max_prob: Some(0.0),
                    local_max_prob: 0.0,
                    background_median_prob: 0.0,
                    three_class_global: None,
                    three_class_face: None,
                    tta_views: 5,
                    inference_ms: 68,
                },
                onnx_ai::RawBalancedModelRun {
                    preset: AiModelPreset::DeepfakeV2Int8,
                    model_id: "deepfake_v2_int8".to_string(),
                    model_name: "Deepfake Detector v2 (INT8 · 83 MB)".to_string(),
                    global_ai_prob: 0.73,
                    face_predictions: vec![onnx_ai::RawFacePrediction {
                        x: face_box.x,
                        y: face_box.y,
                        width: face_box.width,
                        height: face_box.height,
                        detect_score: face_box.score,
                        fake_prob: 0.92,
                        three_class: None,
                    }],
                    local_tiles: vec![
                        onnx_ai::RawTilePrediction {
                            x: 0,
                            y: 0,
                            width: 64,
                            height: 64,
                            is_face: true,
                            fake_prob: 0.92,
                            three_class: None,
                        },
                        onnx_ai::RawTilePrediction {
                            x: 64,
                            y: 0,
                            width: 64,
                            height: 64,
                            is_face: false,
                            fake_prob: 0.05,
                            three_class: None,
                        },
                    ],
                    face_max_prob: Some(0.92),
                    local_max_prob: 0.92,
                    background_median_prob: 0.05,
                    three_class_global: None,
                    three_class_face: None,
                    tta_views: 5,
                    inference_ms: 84,
                },
            ],
            total_inference_ms: 175,
        };

        let ensemble = raw_ensemble_to_core_report(&raw);
        assert_eq!(
            ensemble.recommendation,
            EnsembleRecommendationKind::ModelDisagreementReview
        );
        assert_eq!(ensemble.model_entries[1].face_scores, vec![Some(0.92)]);
        assert_eq!(
            ensemble.model_entries[1].tile_scores,
            vec![Some(0.92), Some(0.05)]
        );
        assert_eq!(ensemble.total_inference_ms, 175);
        assert_eq!(ensemble.model_entries.len(), 2);
        assert_eq!(ensemble.detected_faces.len(), 1);
        assert!((ensemble.detected_faces[0].best_fake_prob - 0.92).abs() < 1e-4);
        // Specialist-weighted face mean: (0.0 * 0.60 + 0.92 * 1.45) / (0.60 + 1.45)
        let expected_face_mean = (0.0 * ModelSpecialty::LegacyDiffusion.face_weight()
            + 0.92 * ModelSpecialty::FaceDeepfake.face_weight())
            / (ModelSpecialty::LegacyDiffusion.face_weight()
                + ModelSpecialty::FaceDeepfake.face_weight());
        assert!((ensemble.detected_faces[0].mean_fake_prob - expected_face_mean).abs() < 1e-4);
        assert_eq!(
            ensemble.detected_faces[0].top_model_name,
            "Deepfake Detector v2 (INT8 · 83 MB)"
        );
        assert_eq!(ensemble.local_tiles.len(), 2);
        assert!((ensemble.local_tiles[0].fake_prob - 0.92).abs() < 1e-4);
        assert!(ensemble.local_tiles[1].fake_prob <= 0.10);

        // Verify store fusion, progress/error helpers, and NeuralLocal canvas overlay rendering
        let mut store = AppStore::new();
        let tab0 = store.open_sample("ai_artwork").unwrap();
        store.ensure_active_base_textures();
        let tab0_id = store.tabs[tab0].id;
        let rev0 = store.tabs[tab0].content_revision;
        let _ = store.ensure_authenticity_report().unwrap();

        // Before ensemble runs, NeuralLocal cleanly returns None
        store.set_forensic_overlay(ForensicCanvasOverlay::NeuralLocal);
        assert!(store.active_forensic_overlay_rgba().is_none());

        store.set_authenticity_ensemble_progress(
            tab0_id,
            Some("正在复核 (1/2)：Deepfake Detector v2…".to_string()),
        );
        assert!(
            store.tabs[tab0]
                .authenticity_cache
                .as_ref()
                .unwrap()
                .ensemble_progress_text
                .is_some()
        );

        store.apply_authenticity_ensemble_result(tab0_id, rev0, ensemble);
        {
            let cache = store.tabs[tab0].authenticity_cache.as_ref().unwrap();
            assert!(!cache.ensemble_running);
            assert!(cache.ensemble_progress_text.is_none());
            assert!(cache.ensemble_error.is_none());
            assert!(cache.report.neural_ensemble.is_some());
            assert!(cache.report.ai_report.neural_result.is_some());
            let ai_cache = store.tabs[tab0].ai_detect_cache.as_ref().unwrap();
            assert!(ai_cache.report.neural_result.is_some());
        }

        // Rebuilding for the same pixels must retain the per-model observations.
        store.tabs[tab0]
            .authenticity_cache
            .as_mut()
            .unwrap()
            .has_decoded_image = false;
        let refreshed = store.ensure_authenticity_report().unwrap();
        assert_eq!(
            refreshed
                .neural_ensemble
                .as_ref()
                .unwrap()
                .model_entries
                .len(),
            2
        );

        // Now ForensicCanvasOverlay::NeuralLocal renders & caches a valid RGBA buffer
        store.set_forensic_overlay(ForensicCanvasOverlay::NeuralLocal);
        let overlay = store
            .active_forensic_overlay_rgba()
            .expect("NeuralLocal overlay should render once neural_ensemble is populated");
        assert!(overlay.width > 0 && overlay.height > 0);
        assert_eq!(
            overlay.pixels.len(),
            (overlay.width as usize) * (overlay.height as usize) * 4
        );
        assert!(
            store.tabs[tab0]
                .authenticity_cache
                .as_ref()
                .unwrap()
                .cached_neural_local_rgba
                .is_some()
        );

        // Error helper clears running & records message
        store.tabs[tab0].authenticity_cache.as_mut().unwrap().ensemble_running = true;
        store.apply_authenticity_ensemble_error(tab0_id, rev0, "simulated error".to_string());
        let cache = store.tabs[tab0].authenticity_cache.as_ref().unwrap();
        assert!(!cache.ensemble_running);
        assert_eq!(cache.ensemble_error.as_deref(), Some("simulated error"));
    }

    #[test]
    fn raw_ensemble_to_core_report_ignores_flat_100_smogy_outlier_on_faces_tiles_and_delta() {
        use lovely_png_core::EnsembleRecommendationKind;

        let face_box = onnx_ai::YunetFaceBox {
            x: 227,
            y: 93,
            width: 30,
            height: 39,
            score: 0.92,
        };
        let raw = onnx_ai::RawEnsembleRunOutput {
            face_detector_used: true,
            detected_faces: vec![face_box],
            model_runs: vec![
                onnx_ai::RawBalancedModelRun {
                    preset: AiModelPreset::Frontier2026Fp16,
                    model_id: "frontier_2026_fp16".to_string(),
                    model_name: "Frontier 2026 FLUX.2 (FP16 · 42 MB)".to_string(),
                    global_ai_prob: 0.0,
                    face_predictions: vec![onnx_ai::RawFacePrediction {
                        x: face_box.x,
                        y: face_box.y,
                        width: face_box.width,
                        height: face_box.height,
                        detect_score: face_box.score,
                        fake_prob: 0.0,
                        three_class: None,
                    }],
                    local_tiles: vec![
                        onnx_ai::RawTilePrediction {
                            x: 0,
                            y: 0,
                            width: 128,
                            height: 128,
                            is_face: true,
                            fake_prob: 0.0,
                            three_class: None,
                        },
                        onnx_ai::RawTilePrediction {
                            x: 128,
                            y: 0,
                            width: 128,
                            height: 128,
                            is_face: false,
                            fake_prob: 0.0,
                            three_class: None,
                        },
                    ],
                    face_max_prob: Some(0.0),
                    local_max_prob: 0.0,
                    background_median_prob: 0.0,
                    three_class_global: None,
                    three_class_face: None,
                    tta_views: 6,
                    inference_ms: 420,
                },
                onnx_ai::RawBalancedModelRun {
                    preset: AiModelPreset::DeepfakeV2Int8,
                    model_id: "deepfake_v2_int8".to_string(),
                    model_name: "Deepfake Detector v2 (INT8 · 83 MB)".to_string(),
                    global_ai_prob: 0.56,
                    face_predictions: vec![onnx_ai::RawFacePrediction {
                        x: face_box.x,
                        y: face_box.y,
                        width: face_box.width,
                        height: face_box.height,
                        detect_score: face_box.score,
                        fake_prob: 0.60,
                        three_class: None,
                    }],
                    local_tiles: vec![
                        onnx_ai::RawTilePrediction {
                            x: 0,
                            y: 0,
                            width: 128,
                            height: 128,
                            is_face: true,
                            fake_prob: 0.60,
                            three_class: None,
                        },
                        onnx_ai::RawTilePrediction {
                            x: 128,
                            y: 0,
                            width: 128,
                            height: 128,
                            is_face: false,
                            fake_prob: 0.55,
                            three_class: None,
                        },
                    ],
                    face_max_prob: Some(0.60),
                    local_max_prob: 0.60,
                    background_median_prob: 0.55,
                    three_class_global: None,
                    three_class_face: None,
                    tta_views: 6,
                    inference_ms: 210,
                },
                onnx_ai::RawBalancedModelRun {
                    preset: AiModelPreset::SmogyInt8,
                    model_id: "smogy_int8".to_string(),
                    model_name: "SMOGY AI Detector (INT8)".to_string(),
                    global_ai_prob: 1.0,
                    face_predictions: vec![onnx_ai::RawFacePrediction {
                        x: face_box.x,
                        y: face_box.y,
                        width: face_box.width,
                        height: face_box.height,
                        detect_score: face_box.score,
                        fake_prob: 1.0,
                        three_class: None,
                    }],
                    local_tiles: vec![
                        onnx_ai::RawTilePrediction {
                            x: 0,
                            y: 0,
                            width: 128,
                            height: 128,
                            is_face: true,
                            fake_prob: 1.0,
                            three_class: None,
                        },
                        onnx_ai::RawTilePrediction {
                            x: 128,
                            y: 0,
                            width: 128,
                            height: 128,
                            is_face: false,
                            fake_prob: 1.0,
                            three_class: None,
                        },
                    ],
                    face_max_prob: Some(1.0),
                    local_max_prob: 1.0,
                    background_median_prob: 1.0,
                    three_class_global: None,
                    three_class_face: None,
                    tta_views: 6,
                    inference_ms: 910,
                },
            ],
            total_inference_ms: 1540,
        };

        let ensemble = raw_ensemble_to_core_report(&raw);
        assert_eq!(ensemble.detected_faces.len(), 1);
        assert!(
            (ensemble.detected_faces[0].best_fake_prob - 0.60).abs() < 1e-4,
            "flat-100% SmogyInt8 outlier must NOT override face best_fake_prob to 1.0, got {}",
            ensemble.detected_faces[0].best_fake_prob
        );
        assert_eq!(
            ensemble.detected_faces[0].top_model_name,
            "Deepfake Detector v2 (INT8 · 83 MB)"
        );
        let expected_face_mean = (0.0 * ModelSpecialty::FrontierModernAi.face_weight()
            + 0.60 * ModelSpecialty::FaceDeepfake.face_weight()
            + 1.0 * ModelSpecialty::LegacyDiffusion.face_weight())
            / (ModelSpecialty::FrontierModernAi.face_weight()
                + ModelSpecialty::FaceDeepfake.face_weight()
                + ModelSpecialty::LegacyDiffusion.face_weight());
        assert!((ensemble.detected_faces[0].mean_fake_prob - expected_face_mean).abs() < 1e-4);

        // Tile scores use non-legacy specialist-weighted blend: 0.65 * weighted_mean + 0.35 * max
        assert_eq!(ensemble.local_tiles.len(), 2);
        assert!(
            ensemble.local_tiles[0].fake_prob < 0.55,
            "face tile must not be painted solid red by flat-100% SMOGY, got {}",
            ensemble.local_tiles[0].fake_prob
        );
        assert!(
            ensemble.local_tiles[1].fake_prob < 0.50,
            "background tile must not be painted solid red by flat-100% SMOGY, got {}",
            ensemble.local_tiles[1].fake_prob
        );
        assert_eq!(
            ensemble.local_tiles[0].top_model_name,
            "Deepfake Detector v2 (INT8 · 83 MB)"
        );
        assert_eq!(
            ensemble.local_tiles[1].top_model_name,
            "Frontier 2026 FLUX.2 (FP16 · 42 MB)"
        );

        // Same-model local_vs_bg_delta <= 0.15 (actual is 0.60 - 0.55 = 0.05) and no false face-swap
        assert!(
            ensemble.local_vs_bg_delta <= 0.15,
            "flat-100% SMOGY must NOT create phantom local_vs_bg_delta > 0.15, got {}",
            ensemble.local_vs_bg_delta
        );
        assert!((ensemble.local_vs_bg_delta - 0.05).abs() < 1e-4);
        assert!((ensemble.local_peak_prob - 0.60).abs() < 1e-4);
        assert_ne!(
            ensemble.recommendation,
            EnsembleRecommendationKind::LocalFaceSwapOrInpaint
        );
    }

    #[test]
    fn authenticity_tab_cache_lifecycle_overlays_ela_neural_and_modal_exclusion() {
        let mut store = AppStore::new();
        let tab0 = store.open_sample("ai_artwork").unwrap();
        store.open_rail_tab(ToolRailTab::AiDetect);
        store.ensure_active_base_textures();

        // 1. Lazy report generation populates both authenticity_cache and ai_detect_cache
        let tab0_id = store.tabs[tab0].id;
        let rev0 = store.tabs[tab0].content_revision;
        {
            let report = store
                .ensure_authenticity_report()
                .expect("authenticity report should generate");
            assert_eq!(report.pillars.len(), 8);
            assert!(report.image_width > 0 && report.image_height > 0);
        }
        assert!(store.tabs[tab0].authenticity_cache.is_some());
        assert!(store.tabs[tab0].ai_detect_cache.is_some());

        // 2. Forensics overlays render valid RGBA buffers for active modes without invalidating report
        //    (`NeuralLocal` cleanly returns `None` until multi-model ensemble has run)
        for mode in ForensicCanvasOverlay::ACTIVE_MODES {
            store.set_forensic_overlay(*mode);
            assert_eq!(store.tabs[tab0].forensic_overlay, *mode);
            if *mode == ForensicCanvasOverlay::NeuralLocal {
                assert!(
                    store.active_forensic_overlay_rgba().is_none(),
                    "NeuralLocal must return None before ensemble inference"
                );
            } else {
                let rgba = store
                    .active_forensic_overlay_rgba()
                    .expect("active forensic overlay should render RGBA");
                assert!(rgba.width > 0 && rgba.height > 0);
                assert_eq!(rgba.pixels.len(), (rgba.width as usize) * (rgba.height as usize) * 4);
            }
        }
        assert!(store.tabs[tab0].authenticity_cache.as_ref().unwrap().cached_ela_rgba.is_some());
        assert!(store.tabs[tab0].authenticity_cache.as_ref().unwrap().cached_block_grid_rgba.is_some());
        assert!(store.tabs[tab0].authenticity_cache.as_ref().unwrap().cached_copy_move_rgba.is_some());

        // 3. ELA parameter clamping + live refresh
        store.set_ela_params(10, 99.0);
        assert_eq!(store.tabs[tab0].ela_quality, 50);
        assert!((store.tabs[tab0].ela_scale - 40.0).abs() < 1e-4);
        assert_eq!(
            store.tabs[tab0].authenticity_cache.as_ref().unwrap().ela_quality,
            50
        );

        // 4. Neural fusion updates BOTH authenticity_cache and ai_detect_cache
        let config_key = store.prefs.ai_neural_config_key();
        store.apply_authenticity_neural_result(
            tab0_id,
            rev0,
            config_key.clone(),
            NeuralModelResult {
                model_id: "deepfake_v2_int8".to_string(),
                model_name: "Deepfake-Detector-v2 (INT8)".to_string(),
                ai_probability: 0.91,
                real_probability: 0.09,
                tta_crops: 5,
                inference_ms: 42,
            },
        );
        let auth_cache = store.tabs[tab0].authenticity_cache.as_ref().unwrap();
        assert_eq!(auth_cache.neural_config_key, config_key);
        assert!(auth_cache.report.ai_report.neural_result.is_some());
        let ai_cache = store.tabs[tab0].ai_detect_cache.as_ref().unwrap();
        assert_eq!(ai_cache.neural_config_key.as_deref(), Some(config_key.as_str()));
        assert!(ai_cache.report.neural_result.is_some());

        // 5. Modal mutual exclusion
        store.open_similarity_modal();
        assert!(store.prefs.similarity_modal_open);
        assert!(!store.show_authenticity_modal);

        store.open_authenticity_modal(AuthenticityModalTab::MetadataAndC2pa);
        assert!(store.show_authenticity_modal);
        assert_eq!(store.authenticity_modal_tab, AuthenticityModalTab::MetadataAndC2pa);
        assert!(!store.prefs.similarity_modal_open);
        assert!(!store.prefs.scanline_modal_open);
        assert!(!store.prefs.settings_open);
        assert!(store.prefs.chunk_editor_modal.is_none());

        store.open_scanline_modal();
        assert!(store.prefs.scanline_modal_open);
        assert!(!store.show_authenticity_modal);

        // 6. Switching tabs preserves tab0's authenticity_cache & forensic_overlay
        store.set_forensic_overlay(ForensicCanvasOverlay::Ela);
        let tab1 = store.open_sample("studio_demo").unwrap();
        assert!(store.tabs[tab1].authenticity_cache.is_none());
        assert_eq!(store.tabs[tab1].forensic_overlay, ForensicCanvasOverlay::None);
        store.select_tab(tab0);
        assert!(store.tabs[tab0].authenticity_cache.is_some());
        assert_eq!(store.tabs[tab0].forensic_overlay, ForensicCanvasOverlay::Ela);

        // 7. Editing the document invalidates authenticity_cache & bumps content_revision
        let text_id = store.tabs[tab0]
            .doc
            .first_chunk(ChunkType::TEXT)
            .expect("ai_artwork should have a tEXt chunk")
            .id;
        let mut edited = store.tabs[tab0].doc.clone();
        edited.remove_chunk(text_id).unwrap();
        store.tabs[tab0].push_edit("Strip tEXt", edited);
        assert!(store.tabs[tab0].authenticity_cache.is_none());
        assert!(store.tabs[tab0].content_revision > rev0);

        // 8. Recompute rebuilds cache cleanly
        store.recompute_authenticity_report();
        assert!(store.tabs[tab0].authenticity_cache.is_some());
    }
}
