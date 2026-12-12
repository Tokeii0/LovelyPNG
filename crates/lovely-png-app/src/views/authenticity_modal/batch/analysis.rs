//! Bound memory by decoding one file at a time. Keep only a small preview and
//! comparable fingerprints. Similarity is undirected and never a model vote.
use super::*;
use crate::onnx_ai::{InferenceOptions, OnnxInferenceOutput};
use crate::state::detect_image_format;
use lovely_png_core::{
    compute_dhash, compute_phash, detect_ai_generic_image, hex_encode, sha256, AiEvidenceKind,
    AiEvidenceStrength, ImageSourceFormat,
};
use serde::Serialize;
use std::io::Read;
use std::path::Path;

pub(super) const EXTENSIONS: &[&str] = &[
    "png", "apng", "jpg", "jpeg", "jfif", "webp", "bmp", "gif", "tif", "tiff",
];
pub(super) const LIMIT: usize = 1024;
const MAX_FILE_BYTES: u64 = 128 * 1024 * 1024;

pub(super) struct Settings {
    pub preset: Option<AiModelPreset>,
    pub custom: Option<PathBuf>,
    pub options: InferenceOptions,
    pub lang: Lang,
}

#[derive(Serialize)]
pub(super) struct Record {
    pub name: String,
    #[serde(serialize_with = "export_result")]
    pub result: Result<Finding, String>,
}

// Runtime and decoder diagnostics can contain absolute paths, usernames and
// custom model details. Keep them in the local view, export only stable codes.
fn export_result<S: serde::Serializer>(
    result: &Result<Finding, String>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    result
        .as_ref()
        .map_err(|_| "read_or_decode_failed")
        .serialize(serializer)
}

fn export_model_error<S: serde::Serializer>(
    error: &Option<String>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    error
        .as_ref()
        .map(|_| "inference_failed")
        .serialize(serializer)
}

#[derive(Serialize)]
pub(super) struct Finding {
    #[serde(skip)]
    path: PathBuf,
    pub format: ImageSourceFormat,
    pub bytes: usize,
    pub width: u32,
    pub height: u32,
    pub generation_marker: bool,
    pub screenshot_hint: bool,
    pub camera_hint: bool,
    pub flat_or_small: bool,
    pub prediction: Option<OnnxInferenceOutput>,
    #[serde(serialize_with = "export_model_error")]
    pub model_error: Option<String>,
    #[serde(flatten)]
    digest: Digest,
    #[serde(skip)]
    pub preview: RgbaImageBuffer,
}

#[derive(Serialize)]
struct Digest {
    file_sha256: String,
    frame_rgba_sha256: String,
    #[serde(skip)]
    phash: u64,
    #[serde(skip)]
    dhash: u64,
    #[serde(skip)]
    palette: Vec<u8>,
    #[serde(skip)]
    has_detail: bool,
}

#[derive(Serialize, PartialEq, Eq, Copy, Clone, Debug)]
#[serde(rename_all = "snake_case")]
pub(super) enum Kind {
    SameFile,
    SameFrame,
    SimilarResized,
    Similar,
}

#[derive(Serialize, Debug)]
pub(super) struct Link {
    pub left: usize,
    pub right: usize,
    pub kind: Kind,
    pub phash_distance: u32,
    pub dhash_distance: u32,
}

#[derive(Serialize, Default)]
pub(super) struct Results {
    pub total: usize,
    pub requested_model: Option<AiModelPreset>,
    pub requested_backend: onnx_ai::InferenceBackend,
    pub tta: bool,
    pub rows: Vec<Record>,
    pub links: Vec<Link>,
}

impl Results {
    // Keep the closest match to an earlier file instead of constructing a
    // clique for repeated copies. Link indices refer to the exported rows.
    pub fn add(&mut self, record: Record) {
        if let Ok(b) = &record.result {
            let right = self.rows.len();
            let matched = self
                .rows
                .iter()
                .enumerate()
                .filter_map(|(left, row)| compare(row.result.as_ref().ok()?, b, left, right))
                .min_by_key(|link| {
                    let rank = match link.kind {
                        Kind::SameFile => 0,
                        Kind::SameFrame => 1,
                        Kind::SimilarResized | Kind::Similar => 2,
                    };
                    (rank, link.phash_distance + link.dhash_distance)
                });
            if let Some(link) = matched {
                self.links.push(link)
            }
        }
        self.rows.push(record);
    }

    pub fn export(&self) -> Result<Vec<u8>, String> {
        let meaning = match self.requested_model {
            Some(AiModelPreset::AiDeepfakeReal3Class) => {
                "Combined AI generation and face swap score"
            }
            Some(AiModelPreset::DeepfakeV2Int8) => "Face swap score",
            Some(AiModelPreset::Custom) => "Score of the configured custom model output",
            Some(_) => "AI generation score",
            None => "No model requested",
        };
        let report = serde_json::json!({
            "format": "LovelyPNG batch 1",
            "complete": self.total == self.rows.len(),
            "ai_probability_meaning": meaning,
            "notes": "Single-model scores are for screening only. Each link joins two zero-based row indices without source direction. At most one closest prior match per row. Animations use one decoded frame.",
            "batch": self
        });
        serde_json::to_vec_pretty(&report).map_err(|e| e.to_string())
    }
}

fn compare(a: &Finding, b: &Finding, left: usize, right: usize) -> Option<Link> {
    let x = &a.digest;
    let y = &b.digest;
    let same_dims = (a.width, a.height) == (b.width, b.height);
    let phash_distance = (x.phash ^ y.phash).count_ones();
    let dhash_distance = (x.dhash ^ y.dhash).count_ones();
    let kind = if x.file_sha256 == y.file_sha256 {
        Kind::SameFile
    } else if same_dims && x.frame_rgba_sha256 == y.frame_rgba_sha256 {
        Kind::SameFrame
    } else {
        // Perceptual hashes alone confuse flat images and color-shifted
        // graphics. Require a similar aspect ratio and coarse color layout.
        let aspect_a = f64::from(a.width) * f64::from(b.height);
        let aspect_b = f64::from(b.width) * f64::from(a.height);
        if phash_distance > 10
            || dhash_distance > 10
            || !x.has_detail
            || !y.has_detail
            || (aspect_a - aspect_b).abs() > aspect_a.max(aspect_b) * 0.04
        {
            return None;
        }
        let distance: usize = x
            .palette
            .iter()
            .zip(&y.palette)
            .map(|(u, v)| u.abs_diff(*v) as usize)
            .sum();
        if distance > x.palette.len() * 14 {
            return None;
        }
        if same_dims {
            Kind::Similar
        } else {
            Kind::SimilarResized
        }
    };
    Some(Link {
        left,
        right,
        kind,
        phash_distance,
        dhash_distance,
    })
}

fn fingerprint(bytes: &[u8], image: &RgbaImageBuffer) -> Digest {
    let reduced = image::ImageBuffer::<image::Rgba<u8>, _>::from_raw(
        image.width,
        image.height,
        image.pixels.as_slice(),
    )
    .expect("RGBA length was validated by the decoder");
    let palette = image::imageops::thumbnail(&reduced, 8, 8).into_raw();
    let has_detail = (0..3).any(|channel| {
        let mut values = palette[channel..].iter().step_by(4);
        let max = values.clone().max().copied().unwrap_or_default();
        values.any(|v| max - v > 22)
    });
    Digest {
        file_sha256: hex_encode(&sha256(bytes)),
        frame_rgba_sha256: hex_encode(&sha256(&image.pixels)),
        phash: compute_phash(image),
        dhash: compute_dhash(image),
        palette,
        has_detail,
    }
}

fn read_bytes(path: &Path, lang: Lang) -> Result<Vec<u8>, String> {
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let meta = file.metadata().map_err(|e| e.to_string())?;
    let too_large = tr(lang, "文件超过 128 MiB", "File exceeds 128 MiB");
    if !meta.is_file() {
        return Err(tr(lang, "无法读取图片文件", "Not a regular file").into());
    }
    if meta.len() > MAX_FILE_BYTES {
        return Err(too_large.into());
    }
    let mut bytes = Vec::new();
    file.take(MAX_FILE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() as u64 > MAX_FILE_BYTES {
        return Err(too_large.into());
    }
    Ok(bytes)
}

// Keep the exact screening result, not all decoded frames or the current model settings.
pub(in crate::views::authenticity_modal) struct WordSource {
    pub name: String,
    path: PathBuf,
    sha256: String,
    prediction: Option<OnnxInferenceOutput>,
    preset: Option<AiModelPreset>,
}

impl WordSource {
    pub(super) fn new(row: &Record, preset: Option<AiModelPreset>) -> Option<Self> {
        let finding = row.result.as_ref().ok()?;
        Some(Self {
            name: row.name.clone(),
            path: finding.path.clone(),
            sha256: finding.digest.file_sha256.clone(),
            prediction: finding.prediction.clone(),
            preset,
        })
    }

    pub fn load(self, lang: Lang) -> Result<word_export::Exam, String> {
        let bytes = read_bytes(&self.path, lang)?;
        if hex_encode(&sha256(&bytes)) != self.sha256 {
            return Err(tr(
                lang,
                "文件已变更，请重新检查",
                "File changed; rescan the batch",
            )
            .into());
        }
        let image = AppStore::decode_comparison_image_bytes(&bytes)?;
        let context = lovely_png_core::FileContextHint {
            file_name: Some(self.name.clone()),
            file_size: Some(bytes.len() as u64),
            ..Default::default()
        };
        let mut report = lovely_png_core::analyze_authenticity_generic(
            &bytes,
            &image,
            detect_image_format(&bytes, Some(&self.path)),
            context,
            90,
            15.,
        );
        let screening = if let Some(prediction) = self.prediction {
            let score = format!(
                "{} · {} {:.2}%",
                prediction.model_id,
                score_label(self.preset, lang),
                prediction.ai_probability * 100.
            );
            lovely_png_core::fuse_authenticity_neural(&mut report, prediction.into());
            score
        } else if self.preset.is_some() {
            tr(lang, "模型推理失败", "Model inference failed").into()
        } else {
            tr(lang, "未运行模型", "No model run").into()
        };
        Ok(word_export::Exam {
            name: self.name,
            report,
            image,
            reference: None,
            modified: false,
            source: screening,
        })
    }
}

fn read_image(path: &Path, name: &str, cfg: &Settings) -> Result<Finding, String> {
    let bytes = read_bytes(path, cfg.lang)?;
    let format = detect_image_format(&bytes, Some(path));
    let image = AppStore::decode_comparison_image_bytes(&bytes)?;
    let detected = detect_ai_generic_image(format, &bytes, &image);
    let screenshot_hint =
        detected
            .evidence
            .iter()
            .any(|e| e.kind == AiEvidenceKind::Screenshot)
            || lovely_png_core::is_screenshot_filename(name)
            || lovely_png_core::has_screenshot_metadata(
                &lovely_png_core::inspect_container_forensics(&bytes, Some(name), None),
            );
    let camera_hint = detected.evidence.iter().any(|e| {
        matches!(
            e.kind,
            AiEvidenceKind::CameraExif | AiEvidenceKind::C2paCredential
        ) && e.strength == AiEvidenceStrength::CounterEvidence
    });
    let digest = fingerprint(&bytes, &image);
    let byte_len = bytes.len();
    drop(bytes);
    let (prediction, model_error) = match cfg.preset.map(|preset| {
        onnx_ai::run_onnx_ai_inference(&image, preset, cfg.custom.as_deref(), cfg.options)
    }) {
        Some(Ok(score)) => (Some(score), None),
        Some(Err(err)) => (None, Some(err)),
        None => (None, None),
    };
    Ok(Finding {
        path: path.to_owned(),
        format,
        bytes: byte_len,
        width: image.width,
        height: image.height,
        generation_marker: detected.has_hard_evidence,
        screenshot_hint,
        camera_hint,
        flat_or_small: detected.scores.is_graphic_or_low_color,
        prediction,
        model_error,
        digest,
        preview: make_preview_thumbnail(&image, 96),
    })
}

pub(super) fn analyze(path: &Path, cfg: &Settings) -> Record {
    let name = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    Record {
        result: read_image(path, &name, cfg),
        name,
    }
}

pub(super) fn folder_paths(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        if !entry.file_type().map_err(|e| e.to_string())?.is_file() {
            continue;
        }
        let path = entry.path();
        if path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| EXTENSIONS.iter().any(|v| ext.eq_ignore_ascii_case(v)))
        {
            files.push(path);
            if files.len() > LIMIT {
                break;
            }
        }
    }
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options() -> Settings {
        Settings {
            preset: None,
            custom: None,
            options: Default::default(),
            lang: Lang::Zh,
        }
    }

    fn sample(seed: u8) -> RgbaImageBuffer {
        let mut image = RgbaImageBuffer::new_transparent(128, 96);
        for (i, p) in image.pixels.chunks_exact_mut(4).enumerate() {
            let (x, y) = (((i % 128) / 8) as u8, ((i / 128) / 8) as u8);
            p.copy_from_slice(&[
                x.wrapping_mul(27).wrapping_add(seed),
                y * 20,
                (x + y).wrapping_mul(13) ^ seed,
                255,
            ]);
        }
        image
    }

    #[test]
    fn batch_distinguishes_identical_bytes_frame_and_resized_content() {
        let dir = std::env::temp_dir().join(format!("lovely-batch-test-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let base = sample(0);
        let png = lovely_png_core::encode_rgba_to_png_bytes(&base).unwrap();
        let smaller = lovely_png_core::resize_rgba_bilinear(&base, 64, 48);
        let small_png = lovely_png_core::encode_rgba_to_png_bytes(&smaller).unwrap();
        let different = lovely_png_core::encode_rgba_to_png_bytes(&sample(127)).unwrap();
        for (name, bytes) in [
            ("one.PNG", png.clone()),
            ("same.png", png.clone()),
            (
                "screenshot.png",
                [png.as_slice(), b"trailing bytes"].concat(),
            ),
            ("small.png", small_png),
            ("different.png", different),
            ("invalid.jpg", b"invalid".to_vec()),
            ("ignored.txt", b"text".to_vec()),
        ] {
            std::fs::write(dir.join(name), bytes).unwrap();
        }
        assert_eq!(folder_paths(&dir).unwrap().len(), 6);
        let mut results = Results {
            total: 6,
            ..Default::default()
        };
        for name in [
            "one.PNG",
            "same.png",
            "screenshot.png",
            "small.png",
            "different.png",
            "invalid.jpg",
        ] {
            results.add(analyze(&dir.join(name), &options()));
            std::fs::remove_file(dir.join(name)).unwrap();
        }
        std::fs::remove_file(dir.join("ignored.txt")).unwrap();
        let exported = results.export().unwrap();
        let destination = dir.join("检查结果");
        let report = destination.with_extension("json");
        write_export(destination.clone(), &exported, Lang::Zh).unwrap();
        assert!(write_export(destination, b"{}", Lang::En).is_err());
        assert!(write_export(dir.join("keep.png"), b"{}", Lang::En).is_err());
        assert_eq!(std::fs::read(&report).unwrap(), exported);
        std::fs::remove_file(report).unwrap();
        std::fs::remove_dir(dir).unwrap();
        let kinds: Vec<_> = results.links.iter().map(|l| l.kind).collect();
        assert_eq!(
            kinds,
            [Kind::SameFile, Kind::SameFrame, Kind::SimilarResized]
        );
        assert!(results.rows[2].result.as_ref().unwrap().screenshot_hint);
        assert!(results.rows[5].result.is_err());
        let json = String::from_utf8(exported).unwrap();
        assert!(!json.contains("preview"));
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed["batch"]["links"][0]["right"], 1);
        assert_eq!(parsed["complete"], true);
        results.total = 7;
        let partial: serde_json::Value =
            serde_json::from_slice(&results.export().unwrap()).unwrap();
        assert_eq!(partial["complete"], false);

        // Simulate backend and decoder diagnostics without needing ONNX.
        let diagnostic = r"Cannot load C:\Users\private-user\work\model.onnx";
        results.requested_model = Some(AiModelPreset::AiDeepfakeReal3Class);
        results.rows[0].result.as_mut().unwrap().model_error = Some(diagnostic.into());
        results.rows[5].result = Err(diagnostic.into());
        let json = String::from_utf8(results.export().unwrap()).unwrap();
        assert!(!json.contains("private-user"));
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        let rows = &parsed["batch"]["rows"];
        assert_eq!(rows[0]["result"]["Ok"]["model_error"], "inference_failed");
        assert_eq!(rows[5]["result"]["Err"], "read_or_decode_failed");
        assert!(parsed["ai_probability_meaning"]
            .as_str()
            .unwrap()
            .contains("face swap"));
    }

    #[test]
    fn word_uses_scanned_prediction_and_rejects_changed_files() {
        let dir = std::env::temp_dir().join(format!("lovely-word-batch-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("source.png");
        std::fs::write(
            &path,
            lovely_png_core::encode_rgba_to_png_bytes(&sample(0)).unwrap(),
        )
        .unwrap();
        let mut record = analyze(&path, &options());
        record.result.as_mut().unwrap().prediction = Some(OnnxInferenceOutput {
            model_id: "fixture".into(),
            model_name: "Fixture".into(),
            ai_probability: 0.73,
            real_probability: 0.27,
            tta_crops: 1,
            inference_ms: 10,
        });
        let source = || WordSource::new(&record, Some(AiModelPreset::Custom)).unwrap();
        let exam = source().load(Lang::En).unwrap();
        assert_eq!(
            exam.report.ai_report.neural_result.unwrap().ai_probability,
            0.73
        );
        std::fs::write(
            &path,
            lovely_png_core::encode_rgba_to_png_bytes(&sample(1)).unwrap(),
        )
        .unwrap();
        assert!(source().load(Lang::En).is_err());
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn never_link_flat_color_collisions() {
        let image = RgbaImageBuffer::new_transparent(24, 24);
        let digest = fingerprint(&[0], &image);
        assert!(!digest.has_detail);
    }

    #[test]
    fn screenshot_names_ignore_folders_and_case() {
        assert!(lovely_png_core::is_screenshot_filename(
            r"pictures\Screen Shot 2026.png"
        ));
        assert!(lovely_png_core::is_screenshot_filename("微信截圖_1840.png"));
        assert!(!lovely_png_core::is_screenshot_filename(
            "screenshots/IMG_48.jpeg"
        ));
    }

    #[test]
    #[ignore = "Requires cached runtime and LOVELY_TEST_IMAGES"]
    fn offline_batch_scan() {
        let mut cfg = options();
        cfg.preset = Some(*onnx_ai::cached_runnable_presets(None).first().unwrap());
        cfg.options.backend = onnx_ai::InferenceBackend::Cpu;
        let paths = std::env::var_os("LOVELY_TEST_IMAGES").unwrap();
        let mut results = Results::default();
        for path in std::env::split_paths(&paths) {
            let row = analyze(&path, &cfg);
            let result = row.result.as_ref().unwrap();
            let score = result
                .prediction
                .as_ref()
                .expect("model ran")
                .ai_probability;
            eprintln!(
                "{} {}x{} score={score:.3} screenshot={}",
                row.name, result.width, result.height, result.screenshot_hint
            );
            assert!((0.0..=1.0).contains(&score));
            results.add(row);
        }
        assert!(!results.rows.is_empty());
    }
}
