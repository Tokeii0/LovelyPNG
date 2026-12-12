//! Bilingual authenticity answer sheets. Only confirmed AI generation selects an
//! automatic answer; observations and counter-evidence remain visible for review.

use crate::ai_detect::{AiEvidenceKind, AiEvidenceStrength};
use crate::authenticity::{AuthenticityReport, AuthenticityVerdict, ToolCategory};
use crate::authenticity_c2pa::{C2paHashStatus, WatermarkConfidenceTier};
use crate::authenticity_tamper::{
    render_block_grid_overlay, render_copy_move_overlay, render_ela_overlay,
    render_neural_local_overlay,
};
use crate::similarity::encode_rgba_to_png_bytes;
use crate::types::{CoreError, RgbaImageBuffer};
use flate2::write::DeflateEncoder;
use flate2::Compression;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::io::Write;

/// Longest side of a sheet's printed area, in EMU (English Metric Units, 914400 per inch).
/// A4 with 2.54 cm margins leaves 9026 twips, and a twip is 635 EMU.
const PAGE_CONTENT_WIDTH_EMU: u64 = 9026 * 635;
/// Tallest an image is printed, so that an image and its answer fit on one page.
const MAX_IMAGE_HEIGHT_EMU: u64 = 2_850_000;
/// Pixels per inch assumed when an image is placed on the page at its own size.
const DPI: u64 = 96;
const EMU_PER_PIXEL: u64 = 914_400 / DPI;
/// Images narrower than this are enlarged, so that a small code stays legible on paper.
const MIN_PRINTED_WIDTH_EMU: u64 = 1_200_000;
/// Upper bound on the number of supporting points listed in an answer.
const MAX_BASIS_POINTS: usize = 6;
/// Tamper scores at or above this count as a finding worth listing.
const NOTABLE_TAMPER_SCORE: f32 = 55.0;

/// The answer ticked under 真伪判断.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AnswerChoice {
    RealImage,
    AiForgedImage,
    /// The analysis did not reach a verdict; both boxes are left empty for a person to tick.
    Undetermined,
}

impl AnswerChoice {
    pub fn label_zh(self) -> &'static str {
        match self {
            AnswerChoice::RealImage => "原始真实图像",
            AnswerChoice::AiForgedImage => "AI 生成图像",
            AnswerChoice::Undetermined => "未能自动判定",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            AnswerChoice::RealImage => "Authentic original",
            AnswerChoice::AiForgedImage => "AI-generated image",
            AnswerChoice::Undetermined => "Not determined automatically",
        }
    }
}

/// Consistency does not establish originality, nor does editing establish AI use.
pub fn answer_choice_for(verdict: AuthenticityVerdict) -> AnswerChoice {
    if verdict == AuthenticityVerdict::AiGeneratedConfirmed {
        AnswerChoice::AiForgedImage
    } else {
        AnswerChoice::Undetermined
    }
}

fn text<'a>(zh: bool, chinese: &'a str, english: &'a str) -> &'a str {
    if zh {
        chinese
    } else {
        english
    }
}

/// An examination image attached to an answer, such as an error-level analysis or a heatmap.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReportEvidenceImage {
    pub caption: String,
    pub image: RgbaImageBuffer,
}

/// One image and its answer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnswerQuestion {
    /// Number shown in the heading, starting at 1.
    pub number: u32,
    pub file_name: String,
    /// The image as examined.
    pub original: Option<RgbaImageBuffer>,
    pub choice: AnswerChoice,
    /// Distinct observations, including counter-evidence. May be empty.
    pub basis_points: Vec<String>,
    /// Facts found by the analysis that the exercise may ask for, as `(label, value)`.
    pub details: Vec<(String, String)>,
    pub evidence_images: Vec<ReportEvidenceImage>,
}

/// Whether every image gets its own file or all of them share one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AnswerReportLayout {
    OneFilePerQuestion,
    SingleFile,
}

impl AnswerReportLayout {
    pub fn label_zh(self) -> &'static str {
        match self {
            AnswerReportLayout::OneFilePerQuestion => "一题一个报告",
            AnswerReportLayout::SingleFile => "全部一个报告",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            AnswerReportLayout::OneFilePerQuestion => "One file per image",
            AnswerReportLayout::SingleFile => "One file for all images",
        }
    }
}

/// Fills in an answer from an authenticity analysis.
///
/// `original` is the image as examined and `evidence_images` the examination images to attach.
/// Text is written in Chinese when `chinese` is set and in English otherwise.
pub fn answer_question_from_report(
    number: u32,
    file_name: impl Into<String>,
    report: &AuthenticityReport,
    original: Option<RgbaImageBuffer>,
    evidence_images: Vec<ReportEvidenceImage>,
    chinese: bool,
) -> AnswerQuestion {
    let choice = answer_choice_for(report.verdict);
    AnswerQuestion {
        number,
        file_name: file_name.into(),
        original,
        choice,
        basis_points: basis_points(report, chinese),
        details: report_details(report, chinese),
        evidence_images,
    }
}

/// Builds the `.docx` files for `questions`, as `(suggested file name, file contents)`.
///
/// `title` is the file name of the single file and the prefix of the per-image files.
pub fn build_answer_reports(
    questions: &[AnswerQuestion],
    layout: AnswerReportLayout,
    title: &str,
    chinese: bool,
) -> Result<Vec<(String, Vec<u8>)>, CoreError> {
    if questions.is_empty() {
        return Ok(Vec::new());
    }
    let title = file_stem(title);
    match layout {
        AnswerReportLayout::SingleFile => {
            let mut docx = Docx::new(chinese);
            docx.paragraph(
                "ReportTitle",
                &if chinese {
                    format!("图像真伪检验报告（共 {} 题）", questions.len())
                } else {
                    format!("Image Authenticity Report ({} images)", questions.len())
                },
            );
            for (index, question) in questions.iter().enumerate() {
                docx.question(question, index > 0)?;
            }
            Ok(vec![(format!("{title}.docx"), docx.finish()?)])
        }
        AnswerReportLayout::OneFilePerQuestion => questions
            .iter()
            .map(|question| {
                let mut docx = Docx::new(chinese);
                docx.question(question, false)?;
                let name = format!(
                    "{title}-Q{}-{}.docx",
                    question.number,
                    file_stem(&question.file_name)
                );
                Ok((name, docx.finish()?))
            })
            .collect(),
    }
}

/// Images with more pixels than this are embedded as JPEG instead of PNG.
const MAX_LOSSLESS_PIXELS: u64 = 1_000_000;

const MAX_PREVIEW_SIDE: u32 = 1600;
const MAX_SOURCE_PIXELS: u64 = 64_000_000;

fn valid_image(image: &RgbaImageBuffer) -> bool {
    let pixels = u64::from(image.width) * u64::from(image.height);
    (1..=MAX_SOURCE_PIXELS).contains(&pixels) && image.pixels.len() as u64 == pixels * 4
}

/// Region coordinates refer to the examined image. Render one full-size overlay
/// at a time and only then reduce it to the document's preview resolution.
pub fn evidence_images_for_report(
    image: &RgbaImageBuffer,
    report: &AuthenticityReport,
    chinese: bool,
) -> Vec<ReportEvidenceImage> {
    let mut images = Vec::new();
    if !valid_image(image)
        || (image.width, image.height) != (report.image_width, report.image_height)
    {
        return images;
    }
    let mut push = |caption: String, overlay: RgbaImageBuffer| {
        let preview = preview(&overlay);
        // A failed ELA probe returns a transparent buffer. Uniform maps add no location information.
        if preview
            .pixels
            .chunks_exact(4)
            .any(|p| p != &preview.pixels[..4])
        {
            let image = match preview {
                Cow::Owned(small) => small,
                Cow::Borrowed(_) => overlay,
            };
            images.push(ReportEvidenceImage { caption, image });
        }
    };
    let ela = &report.ela;
    if ela.grid_w > 0
        && ela.grid_h > 0
        && (50..=98).contains(&ela.quality)
        && (1.0..=40.0).contains(&ela.scale)
    {
        let params = format!("Q={} · ×{}", ela.quality, ela.scale);
        let caption = if chinese {
            format!("ELA 重压缩误差分布（{params}）｜亮区不等于篡改区域")
        } else {
            format!("ELA recompression error ({params}) · Bright areas do not prove manipulation")
        };
        push(caption, render_ela_overlay(image, ela.quality, ela.scale));
    }
    let grid = &report.block_grid;
    if grid.tile_grid_w.checked_mul(grid.tile_grid_h) == Some(grid.tile_anomaly_scores.len())
        && (!grid.suspicious_regions.is_empty()
            || (grid.is_cropped_grid
                && grid.blockiness_score >= 12.0
                && image.width.max(image.height) <= MAX_PREVIEW_SIDE))
    {
        push(
            text(
                chinese,
                "JPEG 块网格与局部压缩差异",
                "JPEG block grid and local compression differences",
            )
            .into(),
            render_block_grid_overlay(image, grid),
        );
    }
    let visible = |x, y, w, h| x < image.width && y < image.height && w > 0 && h > 0;
    if !report.copy_move.matches.is_empty()
        && report.copy_move.matches.iter().all(|m| {
            visible(m.src_x, m.src_y, m.width, m.height)
                && visible(m.dst_x, m.dst_y, m.width, m.height)
                && m.width <= image.width
                && m.height <= image.height
        })
    {
        push(
            text(
                chinese,
                "同图相似区域｜连线标示匹配区域对",
                "Copy-move analysis · Lines connect matching regions",
            )
            .into(),
            render_copy_move_overlay(image, &report.copy_move),
        );
    }
    if let Some(ensemble) = report
        .neural_ensemble
        .as_ref()
        .filter(|e| !e.model_entries.is_empty())
    {
        // Mirror the renderer's minimum visible tile score, not a decision threshold.
        if ensemble
            .detected_faces
            .iter()
            .any(|f| visible(f.x, f.y, f.width, f.height))
            || ensemble.local_tiles.iter().any(|t| {
                (0.35..=1.0).contains(&t.fake_prob) && visible(t.x, t.y, t.width, t.height)
            })
        {
            push(
                text(
                    chinese,
                    "模型局部响应｜仅供定位复核",
                    "Local model response · For visual review only",
                )
                .into(),
                render_neural_local_overlay(image, ensemble),
            );
        }
    }
    images
}

/// Call only on validated RGBA buffers. Borrow small images without duplicating them.
fn preview(image: &RgbaImageBuffer) -> Cow<'_, RgbaImageBuffer> {
    let long = image.width.max(image.height);
    if long <= MAX_PREVIEW_SIDE {
        return Cow::Borrowed(image);
    }
    let scaled = |side: u32| {
        ((u64::from(side) * u64::from(MAX_PREVIEW_SIDE) + u64::from(long) / 2) / u64::from(long))
            .max(1) as u32
    };
    let (width, height) = (scaled(image.width), scaled(image.height));
    let view = image::ImageBuffer::<image::Rgba<u8>, _>::from_raw(
        image.width,
        image.height,
        image.pixels.as_slice(),
    )
    .expect("validated RGBA buffer");
    let pixels = image::imageops::thumbnail(&view, width, height).into_raw();
    Cow::Owned(RgbaImageBuffer {
        width,
        height,
        pixels,
    })
}

/// Encodes an image as JPEG, with transparent pixels composited over white.
fn encode_rgba_as_jpeg(image: &RgbaImageBuffer, quality: u8) -> Result<Vec<u8>, CoreError> {
    let mut rgb = Vec::with_capacity(image.pixels.len() / 4 * 3);
    for px in image.pixels.chunks_exact(4) {
        let alpha = px[3] as u32;
        for c in &px[..3] {
            rgb.push(((*c as u32 * alpha + 255 * (255 - alpha) + 127) / 255) as u8);
        }
    }
    let mut bytes = Vec::new();
    let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, quality);
    encoder
        .encode(
            &rgb,
            image.width,
            image.height,
            image::ExtendedColorType::Rgb8,
        )
        .map_err(|err| CoreError::CompressionFailed(err.to_string()))?;
    Ok(bytes)
}

/// Removes the characters Windows forbids in file names and any extension.
fn file_stem(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| {
            if matches!(c, '\\' | '/' | ':' | '*' | '?' | '"' | '<' | '>' | '|') || c.is_control() {
                '_'
            } else {
                c
            }
        })
        .collect();
    let cleaned = cleaned.trim().trim_end_matches('.');
    let stem = match cleaned.rsplit_once('.') {
        Some((stem, extension)) if !extension.is_empty() && !stem.is_empty() => stem,
        _ => cleaned,
    };
    if stem.is_empty() {
        "report".to_string()
    } else {
        stem.to_string()
    }
}

/// Keep both sides of the AI question ahead of statistical hints. A detector
/// summary, a model vote or a repeated pillar is not another observation.
fn basis_points(report: &AuthenticityReport, zh: bool) -> Vec<String> {
    use AiEvidenceStrength::*;
    let mut points = Vec::new();
    let mut add = |label: &str, value: &str| {
        let value = value.trim().trim_end_matches(['。', '.']);
        if value.is_empty() || points.len() == MAX_BASIS_POINTS {
            return;
        }
        let point = format!("{label}{}{}", text(zh, "：", ": "), clip(value, 180));
        if !points.contains(&point) {
            points.push(point);
        }
    };
    let support = text(zh, "AI 生成线索", "Evidence for AI generation");
    let counter = text(zh, "反向线索", "Counter-evidence");
    let check = text(zh, "交叉核对", "Cross-check");
    let pixel = text(zh, "像素线索", "Pixel observation");
    // Retain a failed integrity check even when many independent detectors fired.
    if matches!(
        report.c2pa_full.hash_status,
        C2paHashStatus::Tampered { .. }
    ) {
        add(
            check,
            text(zh, "C2PA 数据哈希不匹配", "C2PA data hash mismatch"),
        );
    }
    let mut seen = Vec::new();
    for strength in [CounterEvidence, Conclusive, Strong, Moderate] {
        for item in report
            .ai_report
            .evidence
            .iter()
            .filter(|e| e.strength == strength)
        {
            let kind = item.kind;
            if kind == AiEvidenceKind::NeuralModel
                || seen.contains(&(kind, strength == CounterEvidence))
            {
                continue;
            }
            let title = text(zh, &item.title_zh, &item.title_en);
            let detail = text(zh, &item.detail_zh, &item.detail_en);
            let value = match kind {
                // EXIF records a claim, not proof of a real camera.
                AiEvidenceKind::CameraExif if !detail.trim().is_empty() => detail,
                AiEvidenceKind::C2paCredential
                    if strength == Moderate && item.score_delta == 0.0 =>
                {
                    continue
                }
                _ if title.trim().is_empty() => detail,
                _ => title,
            };
            if value.trim().is_empty() {
                continue;
            }
            let label = match strength {
                CounterEvidence => counter,
                _ if matches!(
                    kind,
                    AiEvidenceKind::SpectralFft
                        | AiEvidenceKind::NoiseResidual
                        | AiEvidenceKind::PatchConsistency
                ) =>
                {
                    pixel
                }
                _ => support,
            };
            add(label, value);
            seen.push((kind, strength == CounterEvidence));
        }
    }
    if report.c2pa_full.has_ai_action && !seen.contains(&(AiEvidenceKind::C2paCredential, false)) {
        add(
            support,
            text(
                zh,
                "C2PA 凭证记录了 AI 处理操作",
                "The C2PA manifest declares an AI operation",
            ),
        );
    }
    if let Some(mark) = &report.dwtdct_watermark {
        if mark.tier == WatermarkConfidenceTier::StrongFingerprint {
            if let Some(name) = &mark.matched_signature {
                add(text(zh, "水印指纹匹配", "Watermark signature match"), name);
            }
        }
    }
    if !seen.contains(&(AiEvidenceKind::HardMetadata, false)) {
        if let Some(hit) = report.extended_platforms.first() {
            add(
                text(zh, "平台标识", "Platform marker"),
                text(zh, &hit.platform_name_zh, &hit.platform_name_en),
            );
        }
    }
    for issue in &report.contradictions {
        match issue.id.as_str() {
            // These sensors are described below using measurements, not conclusions.
            "LOCAL_TAMPER_COPY_MOVE"
            | "LOCAL_TAMPER_ELA_BLOCKGRID"
            | "LOCAL_TAMPER_PIXEL_SIGNAL"
            | "CAMERA_EXIF_VS_AI_EVIDENCE"
            | "C2PA_DATA_HASH_BROKEN" => continue,
            _ => add(check, text(zh, &issue.title_zh, &issue.title_en)),
        }
    }
    let pairs = report.copy_move.matches.len();
    if pairs > 0 {
        add(
            pixel,
            &if zh {
                format!("同图内有 {pairs} 对相似区域，需排除重复纹理")
            } else {
                format!("{pairs} matching region pair(s) within the image; check for repeating textures")
            },
        );
    }
    let ela = &report.ela;
    if ela.anomaly_score >= NOTABLE_TAMPER_SCORE && !ela.hotspot_rects.is_empty() {
        let n = ela.hotspot_rects.len();
        add(
            pixel,
            &if zh {
                format!("ELA 显示 {n} 处局部重压缩误差热点")
            } else {
                format!("ELA identified {n} local recompression error hotspot(s)")
            },
        );
    }
    let grid = &report.block_grid;
    if grid.is_cropped_grid {
        let (x, y) = grid.dominant_offset;
        add(
            pixel,
            &if zh {
                format!("JPEG 块网格偏移（横向 {x}、纵向 {y} 像素）")
            } else {
                format!("JPEG block grid offset: {x} px horizontally, {y} px vertically")
            },
        );
    } else if grid.anomaly_score >= NOTABLE_TAMPER_SCORE && !grid.suspicious_regions.is_empty() {
        let n = grid.suspicious_regions.len();
        add(
            pixel,
            &if zh {
                format!("JPEG 块网格分析标出 {n} 处异常区域")
            } else {
                format!("JPEG block analysis flagged {n} region(s)")
            },
        );
    }
    points
}

fn report_details(report: &AuthenticityReport, zh: bool) -> Vec<(String, String)> {
    use AuthenticityVerdict::*;
    let mut details = Vec::new();
    let mut add = |cn: &str, en: &str, value: &str| {
        if !value.trim().is_empty() {
            details.push((text(zh, cn, en).to_owned(), clip(value.trim(), 240)));
        }
    };
    // Explain abstentions rather than repeating the selected answer.
    let reason = match report.verdict {
        AuthenticConsistent => text(
            zh,
            "来源信息一致，不能据此确认是未经编辑的原图",
            "Consistent provenance does not prove this is an unedited original",
        ),
        AiOrSyntheticSuspected => text(
            zh,
            "疑似 AI 生成或合成，尚未证实",
            "AI generation or synthesis is suspected, not established",
        ),
        TamperedOrContradictory => text(
            zh,
            "存在篡改迹象或证据冲突，不能据此认定使用了 AI",
            "Possible manipulation or conflicting evidence does not establish AI use",
        ),
        EditedOrReencoded => text(
            zh,
            "存在编辑或转码迹象，无法据此确定来源",
            "Editing or re-encoding does not establish origin",
        ),
        InsufficientMetadata => text(
            zh,
            "元数据不足，无法确认来源",
            "Insufficient metadata to establish origin",
        ),
        Inconclusive | AiGeneratedConfirmed => "",
    };
    add("复核原因", "Reason for review", reason);
    let magic = &report.container.magic;
    let mut format = magic.format_label.clone();
    if !magic.extension_matches_magic {
        if let Some(ext) = &magic.declared_extension {
            format.push_str(&if zh {
                format!("（与扩展名 .{ext} 不符）")
            } else {
                format!(" (extension .{ext} does not match)")
            });
        }
    }
    if report.image_width > 0 && report.image_height > 0 {
        format.push_str(&format!(
            "  ·  {} × {} px",
            report.image_width, report.image_height
        ));
    }
    add("文件格式", "File format", &format);
    let sep = text(zh, "；", "; ");
    let mut times = Vec::new();
    for event in &report.timeline {
        let stamp = event.timestamp_raw.trim();
        if event.source_key.starts_with("os_")
            || stamp.is_empty()
            || times.iter().any(|(_, t)| *t == stamp)
        {
            continue;
        }
        times.push((
            text(zh, &event.source_label_zh, &event.source_label_en),
            stamp,
        ));
        if times.len() == 3 {
            break;
        }
    }
    add(
        "元数据时间",
        "Recorded timestamps",
        &times
            .iter()
            .map(|(source, stamp)| format!("{source} {stamp}"))
            .collect::<Vec<_>>()
            .join(sep),
    );
    let ai = &report.ai_report;
    let mut tools: Vec<&str> = Vec::new();
    for name in report
        .tool_fingerprints
        .iter()
        .filter(|t| {
            matches!(
                t.category,
                ToolCategory::Camera | ToolCategory::Editor | ToolCategory::AiGenerator
            )
        })
        .map(|t| &t.name)
        .chain(&ai.detected_tools)
        .chain(&report.c2pa_full.detected_generators)
        .chain(
            ai.ai_metadata
                .iter()
                .flat_map(|m| m.software.iter().chain(&m.model)),
        )
    {
        let name = name.trim();
        if !name.is_empty() && !tools.iter().any(|t| t.eq_ignore_ascii_case(name)) {
            tools.push(name);
        }
        if tools.len() == 5 {
            break;
        }
    }
    add("设备与工具线索", "Device and tool clues", &tools.join(sep));
    let c2pa = &report.c2pa_full;
    if c2pa.has_jumbf || c2pa.has_xmp_c2pa {
        match c2pa.hash_status {
            C2paHashStatus::Tampered { .. } => {} // Already a cross-check finding.
            C2paHashStatus::Verified => add(
                "C2PA 数据哈希",
                "C2PA data hash",
                text(
                    zh,
                    "匹配（不等于内容真实）",
                    "Match (not proof of authenticity)",
                ),
            ),
            _ => add(
                "C2PA 数据哈希",
                "C2PA data hash",
                text(zh, "未验证", "Not verified"),
            ),
        }
    }
    if let Some(info) = &ai.national_aigc {
        if let Some(producer) = &info.content_producer {
            add("AIGC 标识中的生成方", "Producer in AIGC label", producer);
        }
        if let Some(id) = &info.produce_id {
            add("AIGC 内容编号", "AIGC production ID", id);
        }
    }
    if let Some(prompt) = ai
        .ai_metadata
        .as_ref()
        .and_then(|m| m.positive_prompt.as_deref())
    {
        add("提示词摘录", "Prompt excerpt", &clip(prompt.trim(), 120));
    }
    let score = if let Some(ensemble) = &report.neural_ensemble {
        match ensemble.model_entries.as_slice() {
            [] => None,
            [one] => Some((1, one.global_ai_prob)),
            models => Some((models.len(), ensemble.effective_ai_probability)),
        }
    } else {
        ai.neural_result.as_ref().map(|m| (1, m.ai_probability))
    };
    if let Some((n, score)) = score.filter(|(_, s)| (0.0..=1.0).contains(s)) {
        let scope = if n == 1 {
            text(zh, "单模型全图", "Single model, full image").to_owned()
        } else if zh {
            format!("{n} 个模型综合")
        } else {
            format!("{n} models combined")
        };
        add(
            "AI 合成检测分数",
            "AI detection score",
            &if zh {
                format!("{score:.3}（{scope}，非概率）")
            } else {
                format!("{score:.3} ({scope}; not a probability)")
            },
        );
    }
    details
}

/// Shortens `text` to at most `max` characters, marking the cut.
fn clip(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max.saturating_sub(1)).collect();
    out.push('…');
    out
}

// ---------------------------------------------------------------------------
// Word document assembly
// ---------------------------------------------------------------------------

fn run(value: &str, properties: &str) -> String {
    format!(
        r#"<w:r><w:rPr>{properties}</w:rPr><w:t xml:space="preserve">{}</w:t></w:r>"#,
        escape_xml(value)
    )
}

/// Builds the parts of one `.docx` file.
struct Docx {
    body: String,
    /// Embedded images, as `(file name inside the archive, encoded bytes)`, in the order they
    /// are linked from the document.
    media: Vec<(String, Vec<u8>)>,
    chinese: bool,
}

impl Docx {
    fn new(chinese: bool) -> Docx {
        Docx {
            body: String::new(),
            media: Vec::new(),
            chinese,
        }
    }

    fn paragraph(&mut self, style: &str, value: &str) {
        self.runs(style, "", &run(value, ""));
    }

    fn runs(&mut self, style: &str, properties: &str, runs: &str) {
        self.body.push_str(&format!(
            r#"<w:p><w:pPr><w:pStyle w:val="{style}"/>{properties}</w:pPr>{runs}</w:p>"#
        ));
    }

    fn image(&mut self, source: &RgbaImageBuffer, caption: &str) -> Result<(), CoreError> {
        if !valid_image(source) {
            return Err(CoreError::InvalidChunkData(format!(
                "Invalid or oversized report image ({} × {})",
                source.width, source.height
            )));
        }
        let image = &*preview(source);
        // Fit both axes at once, using the original aspect ratio even for narrow thumbnails.
        let (w, h) = (f64::from(source.width), f64::from(source.height));
        let scale = (EMU_PER_PIXEL as f64)
            .max(MIN_PRINTED_WIDTH_EMU as f64 / w)
            .min(PAGE_CONTENT_WIDTH_EMU as f64 / w)
            .min(MAX_IMAGE_HEIGHT_EMU as f64 / h);
        let width = (w * scale).round().max(1.0) as u64;
        let height = (h * scale).round().max(1.0) as u64;
        let (data, extension) =
            if u64::from(image.width) * u64::from(image.height) > MAX_LOSSLESS_PIXELS {
                (encode_rgba_as_jpeg(image, 90)?, "jpeg")
            } else {
                (encode_rgba_to_png_bytes(image)?, "png")
            };
        let id = self.media.len() + 1;
        let relationship = format!("rId{}", id + 1);
        let name = format!("image{id}.{extension}");
        self.media.push((name.clone(), data));
        self.body.push_str(&format!(
            "<w:p><w:pPr><w:pStyle w:val=\"Figure\"/><w:keepNext/></w:pPr><w:r><w:drawing>\
<wp:inline distT=\"0\" distB=\"0\" distL=\"0\" distR=\"0\">\
<wp:extent cx=\"{width}\" cy=\"{height}\"/><wp:effectExtent l=\"0\" t=\"0\" r=\"0\" b=\"0\"/>\
<wp:docPr id=\"{id}\" name=\"Picture {id}\"/>\
<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a=\"{DRAWINGML}\" noChangeAspect=\"1\"/></wp:cNvGraphicFramePr>\
<a:graphic xmlns:a=\"{DRAWINGML}\"><a:graphicData uri=\"{PICTURE}\">\
<pic:pic xmlns:pic=\"{PICTURE}\">\
<pic:nvPicPr><pic:cNvPr id=\"{id}\" name=\"{name}\"/><pic:cNvPicPr/></pic:nvPicPr>\
<pic:blipFill><a:blip r:embed=\"{relationship}\"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>\
<pic:spPr><a:xfrm><a:off x=\"0\" y=\"0\"/><a:ext cx=\"{width}\" cy=\"{height}\"/></a:xfrm>\
<a:prstGeom prst=\"rect\"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>\
</a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>"
        ));
        self.paragraph("Caption", caption);
        Ok(())
    }

    fn question(&mut self, q: &AnswerQuestion, new_page: bool) -> Result<(), CoreError> {
        let zh = self.chinese;
        let sep = text(zh, "：", ": ");
        let heading = format!("Q{}{sep}{}", q.number, q.file_name);
        self.runs(
            "Heading1",
            if new_page { "<w:pageBreakBefore/>" } else { "" },
            &run(&heading, ""),
        );
        if let Some(original) = &q.original {
            self.image(
                original,
                text(
                    zh,
                    "原图预览（仅供比对）",
                    "Original image preview · For comparison only",
                ),
            )?;
        }
        let mut choices = run(text(zh, "真伪判断    ", "Assessment    "), "<w:b/>");
        for choice in [AnswerChoice::RealImage, AnswerChoice::AiForgedImage] {
            choices.push_str(&run(if choice == q.choice { "☑" } else { "☐" },
                r#"<w:rFonts w:ascii="Segoe UI Symbol" w:hAnsi="Segoe UI Symbol" w:eastAsia="Segoe UI Symbol"/>"#));
            let label = text(zh, choice.label_zh(), choice.label_en());
            choices.push_str(&run(&format!(" {label}    "), ""));
        }
        self.runs("Normal", "", &choices);
        let mut points = Vec::new();
        for point in &q.basis_points {
            let value = point.trim();
            if !value.is_empty() && !points.contains(&value) {
                points.push(value);
            }
        }
        let undetermined = q.choice == AnswerChoice::Undetermined;
        if undetermined || points.len() < 2 {
            let mut notice = String::new();
            if undetermined {
                notice.push_str(text(zh, "未能自动判定。", "Undetermined. "));
            }
            notice.push_str(if points.len() < 2 {
                text(zh, "有效依据不足两点，请人工复核并补充证据。", "Fewer than two distinct observations. Manual review and additional evidence required.")
            } else {
                text(zh, "请人工复核。", "Manual review required.")
            });
            self.paragraph("Review", &notice);
        }
        if !points.is_empty() {
            self.paragraph(
                "Heading2",
                text(zh, "判断依据与反向线索", "Evidence and counter-evidence"),
            );
            for (i, point) in points.iter().enumerate() {
                self.runs(
                    "Point",
                    "",
                    &(run(&format!("{}.  ", i + 1), "<w:b/>") + &run(point, "")),
                );
            }
        }
        if !q.details.is_empty() {
            self.paragraph("Heading2", text(zh, "检验记录", "Examination facts"));
            for (label, value) in &q.details {
                self.runs(
                    "Detail",
                    "",
                    &(run(&format!("{label}{sep}"), "<w:b/>") + &run(value, "")),
                );
            }
        }
        if !q.evidence_images.is_empty() {
            self.paragraph("Heading2", text(zh, "检验图", "Examination images"));
            for (i, evidence) in q.evidence_images.iter().enumerate() {
                let label = text(zh, "图", "Figure");
                self.image(
                    &evidence.image,
                    &format!("{label} {}  {}", i + 1, evidence.caption),
                )?;
            }
        }
        Ok(())
    }

    fn finish(self) -> Result<Vec<u8>, CoreError> {
        let mut entries: Vec<(String, Vec<u8>)> = vec![
            ("[Content_Types].xml".to_string(), CONTENT_TYPES.into()),
            ("_rels/.rels".to_string(), ROOT_RELS.into()),
            (
                "word/document.xml".to_string(),
                self.document().into_bytes(),
            ),
            ("word/styles.xml".to_string(), STYLES.into()),
            (
                "word/_rels/document.xml.rels".to_string(),
                self.relationships().into_bytes(),
            ),
        ];
        for (name, data) in self.media {
            entries.push((format!("word/media/{name}"), data));
        }
        write_zip(&entries)
    }

    fn relationships(&self) -> String {
        let mut xml = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\
<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\
<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles\" Target=\"styles.xml\"/>");
        for (index, (name, _)) in self.media.iter().enumerate() {
            xml.push_str(&format!(
                "<Relationship Id=\"rId{}\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/image\" Target=\"media/{name}\"/>",
                index + 2
            ));
        }
        xml.push_str("</Relationships>");
        xml
    }

    fn document(&self) -> String {
        format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\
<w:document xmlns:w=\"{WORDPROCESSINGML}\" xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" \
xmlns:wp=\"http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing\">\
<w:body>{body}<w:sectPr><w:pgSz w:w=\"11906\" w:h=\"16838\"/>\
<w:pgMar w:top=\"1440\" w:right=\"1440\" w:bottom=\"1440\" w:left=\"1440\" w:header=\"708\" w:footer=\"708\" w:gutter=\"0\"/>\
</w:sectPr></w:body></w:document>",
            body = self.body
        )
    }
}

const WORDPROCESSINGML: &str = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
const PICTURE: &str = "http://schemas.openxmlformats.org/drawingml/2006/picture";
const DRAWINGML: &str = "http://schemas.openxmlformats.org/drawingml/2006/main";

const CONTENT_TYPES: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\
<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">\
<Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>\
<Default Extension=\"xml\" ContentType=\"application/xml\"/>\
<Default Extension=\"png\" ContentType=\"image/png\"/>\
<Default Extension=\"jpeg\" ContentType=\"image/jpeg\"/>\
<Override PartName=\"/word/document.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml\"/>\
<Override PartName=\"/word/styles.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml\"/>\
</Types>";

const ROOT_RELS: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\
<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\
<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument\" Target=\"word/document.xml\"/>\
</Relationships>";

const STYLES: &str = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:docDefaults><w:rPrDefault><w:rPr>
<w:rFonts w:ascii="Segoe UI" w:hAnsi="Segoe UI" w:eastAsia="微软雅黑"/>
<w:color w:val="243649"/><w:sz w:val="21"/><w:szCs w:val="21"/></w:rPr></w:rPrDefault>
<w:pPrDefault><w:pPr><w:widowControl/><w:spacing w:after="65" w:line="312" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>
<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>
<w:style w:type="paragraph" w:styleId="ReportTitle"><w:name w:val="Report Title"/><w:basedOn w:val="Normal"/>
<w:pPr><w:keepNext/><w:spacing w:after="160"/><w:jc w:val="center"/></w:pPr><w:rPr><w:b/><w:color w:val="173852"/><w:sz w:val="34"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:qFormat/>
<w:pPr><w:keepNext/><w:keepLines/><w:pBdr><w:bottom w:val="single" w:sz="8" w:space="4" w:color="287877"/></w:pBdr><w:spacing w:after="140"/><w:outlineLvl w:val="0"/></w:pPr>
<w:rPr><w:b/><w:color w:val="173852"/><w:sz w:val="26"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:qFormat/>
<w:pPr><w:keepNext/><w:spacing w:before="120" w:after="60"/><w:outlineLvl w:val="1"/></w:pPr><w:rPr><w:b/><w:color w:val="176563"/><w:sz w:val="23"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Point"><w:name w:val="Observation"/><w:basedOn w:val="Normal"/>
<w:pPr><w:keepLines/><w:spacing w:after="85"/><w:ind w:left="320" w:hanging="320"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="Review"><w:name w:val="Review"/><w:basedOn w:val="Normal"/>
<w:pPr><w:keepLines/><w:shd w:val="clear" w:fill="FFF5DE"/><w:ind w:left="100"/></w:pPr><w:rPr><w:b/><w:color w:val="864810"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Detail"><w:name w:val="Report Detail"/><w:basedOn w:val="Normal"/>
<w:pPr><w:spacing w:after="45"/></w:pPr><w:rPr><w:sz w:val="20"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Figure"><w:name w:val="Figure"/><w:basedOn w:val="Normal"/>
<w:pPr><w:spacing w:after="0"/><w:jc w:val="center"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="Caption"><w:name w:val="caption"/><w:basedOn w:val="Normal"/>
<w:pPr><w:keepLines/><w:spacing w:after="110"/><w:jc w:val="center"/></w:pPr><w:rPr><w:color w:val="486073"/><w:sz w:val="18"/></w:rPr></w:style>
</w:styles>"#;

/// Replaces the characters that cannot appear in XML text and drops the ones XML forbids.
fn escape_xml(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '\u{FFFE}' | '\u{FFFF}' => {}
            c if c.is_control() && !matches!(c, '\t' | '\n' | '\r') => {}
            c => out.push(c),
        }
    }
    out
}

// ZIP64 is not emitted. Never truncate a length or write a ZIP64 sentinel.
fn zip_limit() -> CoreError {
    CoreError::CompressionFailed("DOCX exceeds classic ZIP limits".into())
}

fn zip_size(n: usize) -> Result<u32, CoreError> {
    u32::try_from(n)
        .ok()
        .filter(|&v| v != u32::MAX)
        .ok_or_else(zip_limit)
}

fn write_zip(entries: &[(String, Vec<u8>)]) -> Result<Vec<u8>, CoreError> {
    if entries.len() >= u16::MAX as usize {
        return Err(zip_limit());
    }
    let count = entries.len() as u16;
    let mut out = Vec::new();
    let mut directory = Vec::new();
    for (name, data) in entries {
        let name_len = u16::try_from(name.len()).map_err(|_| zip_limit())?;
        let original_len = zip_size(data.len())?;
        let offset = zip_size(out.len())?;
        // PNG and JPEG are already compressed. Avoid another full-size copy.
        let mut compressed = Vec::new();
        if !name.starts_with("word/media/") {
            let mut encoder = DeflateEncoder::new(&mut compressed, Compression::default());
            encoder
                .write_all(data)
                .and_then(|_| encoder.finish())
                .map_err(|err| CoreError::CompressionFailed(err.to_string()))?;
        }
        let (method, stored) = if !compressed.is_empty() && compressed.len() < data.len() {
            (8u16, &compressed)
        } else {
            (0u16, data)
        };
        let stored_len = zip_size(stored.len())?;
        // Include both fixed headers, both names, the directory and the EOCD.
        let end = u64::from(offset)
            + 30
            + 46
            + 2 * u64::from(name_len)
            + u64::from(stored_len)
            + directory.len() as u64
            + 22;
        if end >= u64::from(u32::MAX) || end > isize::MAX as u64 {
            return Err(zip_limit());
        }
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        let common = out.len();
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0x0800u16.to_le_bytes()); // UTF-8 names
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0x0021u16.to_le_bytes()); // DOS epoch, not a claimed capture date
        out.extend_from_slice(&crc32fast::hash(data).to_le_bytes());
        out.extend_from_slice(&stored_len.to_le_bytes());
        out.extend_from_slice(&original_len.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());

        directory.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        directory.extend_from_slice(&20u16.to_le_bytes());
        directory.extend_from_slice(&out[common..]);
        directory.extend_from_slice(&[0; 10]); // comment, disk, internal and external attributes
        directory.extend_from_slice(&offset.to_le_bytes());
        directory.extend_from_slice(name.as_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(stored);
    }
    let directory_offset = zip_size(out.len())?;
    let directory_size = zip_size(directory.len())?;
    out.extend_from_slice(&directory);
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&directory_size.to_le_bytes());
    out.extend_from_slice(&directory_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::authenticity::{analyze_authenticity_png, FileContextHint};
    use crate::types::PngDocument;
    use flate2::read::DeflateDecoder;
    use std::io::Read;

    fn gradient(width: u32, height: u32) -> RgbaImageBuffer {
        let mut pixels = Vec::with_capacity(width as usize * height as usize * 4);
        for y in 0..height {
            for x in 0..width {
                pixels.extend_from_slice(&[
                    (x * 255 / width) as u8,
                    (y * 255 / height) as u8,
                    128,
                    255,
                ]);
            }
        }
        RgbaImageBuffer {
            width,
            height,
            pixels,
        }
    }

    /// Start from the EOCD, as Word does. A local-header-only reader would miss
    /// malformed central offsets, incorrect directory sizes and truncated counts.
    fn read_zip(bytes: &[u8]) -> Vec<(String, Vec<u8>)> {
        let u16_at = |i: usize| u16::from_le_bytes(bytes[i..i + 2].try_into().unwrap()) as usize;
        let u32_at = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as usize;
        let end = bytes.len() - 22;
        assert_eq!(u32_at(end), 0x0605_4b50);
        assert_eq!(u32_at(end + 4), 0);
        assert_eq!(u16_at(end + 20), 0);
        let count = u16_at(end + 10);
        assert_eq!(u16_at(end + 8), count);
        let central = u32_at(end + 16);
        assert_eq!(central + u32_at(end + 12), end);
        let (mut pos, mut dir) = (0, central);
        let mut entries = Vec::new();
        for _ in 0..count {
            assert_eq!(u32_at(dir), 0x0201_4b50);
            assert_eq!(u32_at(dir + 42), pos);
            assert_eq!(u32_at(pos), 0x0403_4b50);
            assert_eq!(&bytes[dir + 6..dir + 32], &bytes[pos + 4..pos + 30]);
            assert_eq!(u16_at(dir + 8), 0x800);
            assert_eq!(u16_at(dir + 30) + u16_at(dir + 32) + u16_at(dir + 34), 0);
            let len = u16_at(dir + 28);
            let name = &bytes[dir + 46..dir + 46 + len];
            assert_eq!(name, &bytes[pos + 30..pos + 30 + len]);
            let start = pos + 30 + len;
            pos = start + u32_at(dir + 20);
            let raw = &bytes[start..pos];
            let data = match u16_at(dir + 10) {
                0 => raw.to_vec(),
                8 => {
                    let mut out = Vec::new();
                    DeflateDecoder::new(raw).read_to_end(&mut out).unwrap();
                    out
                }
                other => panic!("Unexpected ZIP method {other}"),
            };
            assert_eq!(u32_at(dir + 24), data.len());
            assert_eq!(u32_at(dir + 16), crc32fast::hash(&data) as usize);
            entries.push((String::from_utf8(name.to_vec()).unwrap(), data));
            dir += 46 + len;
        }
        assert_eq!((pos, dir), (central, end));
        entries
    }

    #[test]
    fn classic_zip_rejects_overflow_and_round_trips_utf8() {
        assert!(zip_size(u32::MAX as usize).is_err());
        assert!(write_zip(&[("x".repeat(65536), vec![])]).is_err());
        assert!(write_zip(&vec![(String::new(), Vec::new()); 65535]).is_err());
        let entries = vec![
            ("证据.xml".into(), vec![42; 1000]),
            ("small".into(), vec![1]),
        ];
        assert_eq!(read_zip(&write_zip(&entries).unwrap()), entries);
    }

    fn part<'a>(entries: &'a [(String, Vec<u8>)], name: &str) -> &'a str {
        std::str::from_utf8(&entries.iter().find(|(n, _)| n == name).expect(name).1).unwrap()
    }

    fn question(number: u32, file_name: &str, choice: AnswerChoice) -> AnswerQuestion {
        AnswerQuestion {
            number,
            file_name: file_name.to_string(),
            original: Some(gradient(64, 48)),
            choice,
            basis_points: vec!["元数据异常".to_string(), "块网格偏移".to_string()],
            details: vec![("文件格式".to_string(), "JPEG".to_string())],
            evidence_images: vec![ReportEvidenceImage {
                caption: "ELA 误差级别分析".to_string(),
                image: gradient(32, 32),
            }],
        }
    }

    #[test]
    fn only_confirmed_ai_is_ticked_automatically() {
        use AuthenticityVerdict::*;
        for verdict in [
            AuthenticConsistent,
            AiOrSyntheticSuspected,
            TamperedOrContradictory,
            Inconclusive,
            EditedOrReencoded,
            InsufficientMetadata,
        ] {
            assert_eq!(answer_choice_for(verdict), AnswerChoice::Undetermined);
        }
        assert_eq!(
            answer_choice_for(AiGeneratedConfirmed),
            AnswerChoice::AiForgedImage
        );
    }

    #[test]
    fn single_file_layout_puts_every_image_in_one_document() {
        let questions = [
            question(1, "a.jpg", AnswerChoice::AiForgedImage),
            question(2, "b.png", AnswerChoice::RealImage),
        ];
        let files = build_answer_reports(
            &questions,
            AnswerReportLayout::SingleFile,
            "AI鉴伪/个人",
            true,
        )
        .unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].0, "AI鉴伪_个人.docx");

        let entries = read_zip(&files[0].1);
        let names: Vec<&str> = entries.iter().map(|(name, _)| name.as_str()).collect();
        for required in [
            "[Content_Types].xml",
            "_rels/.rels",
            "word/document.xml",
            "word/styles.xml",
            "word/_rels/document.xml.rels",
            "word/media/image1.png",
            "word/media/image3.png",
        ] {
            assert!(names.contains(&required), "{names:?}");
        }
        assert_eq!(
            names.iter().filter(|name| name.ends_with(".png")).count(),
            4
        );

        let document = part(&entries, "word/document.xml");
        assert!(document.contains("Q1：a.jpg") && document.contains("Q2：b.png"));
        assert!(document.contains("图像真伪检验报告（共 2 题）"));
        assert_eq!(document.matches("☑").count(), 2);
        assert_eq!(document.matches("原图预览").count(), 2);
        assert_eq!(document.matches(r#"w:val="Point""#).count(), 4);
        assert_eq!(document.matches("<w:pageBreakBefore/>").count(), 1);
        assert!(!document.contains("<w:br"));
        assert_eq!(document.matches(r#"<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">"#).count(), 4);
        assert_eq!(document.matches("<w:drawing>").count(), 4);
        let rels = part(&entries, "word/_rels/document.xml.rels");
        for id in 1..=4 {
            let rid = id + 1;
            assert_eq!(
                document.matches(&format!(r#"r:embed="rId{rid}""#)).count(),
                1
            );
            assert!(rels.contains(&format!(r#"Id="rId{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/image{id}.png""#)));
        }
        assert!(part(&entries, "word/styles.xml").contains(r#"w:line="312" w:lineRule="auto""#));
    }

    #[test]
    fn per_image_layout_writes_one_file_per_image() {
        let questions = [
            question(1, "IMG_001.jpg", AnswerChoice::RealImage),
            question(2, "证据:第2题.png", AnswerChoice::Undetermined),
        ];
        let files = build_answer_reports(
            &questions,
            AnswerReportLayout::OneFilePerQuestion,
            "报告",
            true,
        )
        .unwrap();
        let names: Vec<&str> = files.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(names, ["报告-Q1-IMG_001.docx", "报告-Q2-证据_第2题.docx"]);

        let first_entries = read_zip(&files[0].1);
        let first = part(&first_entries, "word/document.xml");
        assert!(first.contains("Q1：") && !first.contains("Q2："));
        assert!(!first.contains("<w:br w:type=\"page\"/>"));
        let second_entries = read_zip(&files[1].1);
        let second = part(&second_entries, "word/document.xml");
        // Without a verdict nothing is ticked and a person is asked to tick.
        assert!(!second.contains("☑"));
        assert!(second.contains("未能自动判定"));
    }

    #[test]
    fn text_is_escaped_and_no_images_gives_no_files() {
        let odd = question(1, "a<b>&c\".png", AnswerChoice::RealImage);
        let files =
            build_answer_reports(&[odd], AnswerReportLayout::SingleFile, "r", false).unwrap();
        let entries = read_zip(&files[0].1);
        let document = part(&entries, "word/document.xml");
        assert!(document.contains("Q1: a&lt;b&gt;&amp;c\".png"));
        assert!(!document.contains("a<b>"));
        assert!(document.contains("Authentic original"));
        assert!(
            build_answer_reports(&[], AnswerReportLayout::SingleFile, "r", true)
                .unwrap()
                .is_empty()
        );
    }

    fn sample() -> AuthenticityReport {
        let image = gradient(96, 72);
        let png = encode_rgba_to_png_bytes(&image).unwrap();
        let doc = PngDocument::from_bytes(&png).unwrap();
        let mut report = analyze_authenticity_png(
            &doc,
            &png,
            Some(&image),
            FileContextHint::default(),
            73,
            8.5,
        );
        report.ai_report.evidence.clear();
        report.contradictions.clear();
        report.copy_move.matches.clear();
        report.block_grid.is_cropped_grid = false;
        report.block_grid.suspicious_regions.clear();
        report.ela.hotspot_rects.clear();
        report.dwtdct_watermark = None;
        report
    }

    #[test]
    fn no_padding_or_unwarranted_conclusions() {
        let mut report = sample();
        report.verdict = AuthenticityVerdict::AuthenticConsistent;
        report.ai_report.summary_zh = "不应重复的综合结论".into();
        let mut q = answer_question_from_report(1, "sample.png", &report, None, vec![], true);
        assert!(q.basis_points.is_empty());
        assert_eq!(q.choice, AnswerChoice::Undetermined);
        assert!(q
            .details
            .iter()
            .any(|(label, v)| label == "文件格式" && v.contains("PNG")));
        for points in [
            vec![],
            vec!["同一条".into(), " 同一条 ".into(), String::new()],
        ] {
            q.basis_points = points;
            let mut doc = Docx::new(true);
            doc.question(&q, false).unwrap();
            assert!(doc.body.contains("不足两点，请人工复核"));
            assert!(doc.body.contains("不能据此确认"));
            assert!(!doc.body.contains("综合结论") && !doc.body.contains('☑'));
            assert!(doc.body.matches("同一条").count() <= 1);
        }
    }

    #[test]
    fn confirmed_answer_keeps_counter_evidence_and_scores_are_not_probabilities() {
        use crate::ai_detect::{AiEvidenceItem, NeuralModelResult};
        let mut report = sample();
        report.verdict = AuthenticityVerdict::AiGeneratedConfirmed;
        let supporting = AiEvidenceItem {
            kind: AiEvidenceKind::HardMetadata,
            strength: AiEvidenceStrength::Conclusive,
            score_delta: 90.0,
            title_zh: "生成元数据".into(),
            title_en: "Generator metadata".into(),
            detail_zh: String::new(),
            detail_en: String::new(),
            explain_zh: String::new(),
            explain_en: String::new(),
            chunk_index: None,
        };
        report.ai_report.evidence = vec![supporting.clone(); 10];
        report.ai_report.evidence.push(AiEvidenceItem {
            kind: AiEvidenceKind::CameraExif,
            strength: AiEvidenceStrength::CounterEvidence,
            detail_zh: "EXIF 含曝光字段".into(),
            detail_en: "Exposure tags in EXIF".into(),
            ..supporting
        });
        report.ai_report.neural_result = Some(NeuralModelResult {
            model_id: "a".into(),
            model_name: "A".into(),
            ai_probability: 0.81,
            real_probability: 0.19,
            tta_crops: 1,
            inference_ms: 10,
        });
        let q = answer_question_from_report(1, "a.png", &report, None, vec![], false);
        assert_eq!(
            q.basis_points,
            [
                "Counter-evidence: Exposure tags in EXIF",
                "Evidence for AI generation: Generator metadata"
            ]
        );
        let mut doc = Docx::new(false);
        doc.question(&q, false).unwrap();
        assert!(doc.body.contains("0.810") && doc.body.contains("not a probability"));
        assert!(!doc.body.contains('%') && !doc.body.contains("confidence"));
        assert!(doc.body.contains("File format: ") && !doc.body.contains('：'));
        assert!(doc.body.contains("AI-generated image") && !doc.body.contains("deepfake"));
        report
            .ai_report
            .neural_result
            .as_mut()
            .unwrap()
            .ai_probability = f32::NAN;
        assert!(!report_details(&report, true)
            .iter()
            .any(|(_, v)| v.contains("NaN")));
    }

    #[test]
    fn ensemble_requires_real_outputs_and_visible_local_signals() {
        use crate::ai_detect::{
            build_per_model_ensemble_entry, summarize_neural_ensemble, ModelSpecialty,
            NeuralTileScore,
        };
        let mut report = sample();
        report.ela.grid_w = 0;
        let image = gradient(96, 72);
        let tile = NeuralTileScore {
            x: 12,
            y: 12,
            width: 40,
            height: 40,
            is_face_region: false,
            fake_prob: 0.85,
            top_model_name: "A".into(),
        };
        report.neural_ensemble = Some(summarize_neural_ensemble(
            vec![],
            vec![],
            vec![tile.clone()],
            false,
        ));
        assert!(evidence_images_for_report(&image, &report, true).is_empty());
        assert!(!report_details(&report, true)
            .iter()
            .any(|(k, _)| k.contains("分数")));
        let model = |id| {
            build_per_model_ensemble_entry(
                id,
                id,
                ModelSpecialty::Custom,
                0.45,
                None,
                0.85,
                0.35,
                None,
                None,
                1,
                1,
            )
        };
        let mut ensemble =
            summarize_neural_ensemble(vec![model("A"), model("B")], vec![], vec![tile], false);
        ensemble.reason_zh = "不应输出的模型结论".into();
        let score = format!("{:.3}", ensemble.effective_ai_probability);
        report.neural_ensemble = Some(ensemble);
        let details = report_details(&report, true);
        assert!(details
            .iter()
            .any(|(_, v)| v.contains(&score) && v.contains("2 个模型综合，非概率")));
        assert!(!details.iter().any(|(_, v)| v.contains("不应输出")));
        assert!(basis_points(&report, true).is_empty());
        assert_eq!(evidence_images_for_report(&image, &report, true).len(), 1);
        report.neural_ensemble.as_mut().unwrap().local_tiles[0].fake_prob = 0.1;
        assert!(evidence_images_for_report(&image, &report, true).is_empty());
    }

    #[test]
    fn overlays_use_report_parameters_and_original_coordinates() {
        use crate::authenticity_tamper::CopyMoveMatch;
        let mut report = sample();
        let image = gradient(96, 72);
        let overlays = evidence_images_for_report(&image, &report, true);
        assert_eq!(overlays.len(), 1);
        assert_eq!(overlays[0].image, render_ela_overlay(&image, 73, 8.5));
        assert!(overlays[0].caption.contains("Q=73") && overlays[0].caption.contains("×8.5"));
        let wide = gradient(3200, 80);
        assert!(evidence_images_for_report(&wide, &report, true).is_empty());
        report.image_width = wide.width;
        report.image_height = wide.height;
        report.ela.grid_w = 0;
        report.copy_move.matches.push(CopyMoveMatch {
            src_x: 1800,
            src_y: 10,
            dst_x: 3000,
            dst_y: 40,
            width: 32,
            height: 32,
            block_count: 4,
            similarity: 98.0,
        });
        let overlays = evidence_images_for_report(&wide, &report, false);
        assert_eq!(overlays.len(), 1);
        let full = render_copy_move_overlay(&wide, &report.copy_move);
        assert_eq!(overlays[0].image.width, 1600);
        assert!(overlays[0].image == *preview(&full));
    }

    #[test]
    fn invalid_images_fail_without_rendering_and_extreme_aspects_are_bounded() {
        let mut doc = Docx::new(false);
        let report = sample();
        for (width, height) in [
            (0, 1),
            (1, 0),
            (3, 4),
            (u32::MAX, u32::MAX),
            (1, 64_000_001),
        ] {
            let bad = RgbaImageBuffer {
                width,
                height,
                pixels: vec![],
            };
            assert!(doc.image(&bad, "bad").is_err());
            assert!(evidence_images_for_report(&bad, &report, false).is_empty());
        }
        doc.image(&gradient(1, 100_000), "tall").unwrap();
        assert!(doc
            .body
            .contains(&format!(r#"cy="{MAX_IMAGE_HEIGHT_EMU}""#)));
        assert!(!doc.body.contains(r#"cx="0""#));
        doc.image(&gradient(2000, 1500), "large").unwrap();
        let jpeg = image::load_from_memory(&doc.media[1].1).unwrap();
        assert_eq!((jpeg.width(), jpeg.height()), (1600, 1200));
    }

    #[test]
    fn file_names_lose_forbidden_characters_and_extensions() {
        assert_eq!(file_stem("AI鉴伪-个人.docx"), "AI鉴伪-个人");
        assert_eq!(file_stem("a:b/c*d?.jpg"), "a_b_c_d_");
        assert_eq!(file_stem("  .hidden"), ".hidden");
        assert_eq!(file_stem(""), "report");
        assert_eq!(file_stem("no-extension"), "no-extension");
    }
}
