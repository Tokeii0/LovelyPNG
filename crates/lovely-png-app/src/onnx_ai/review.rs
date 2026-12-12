//! Extra measurements are opt-in. They never change the document or its verdict.
use super::*;
use image::codecs::jpeg::JpegEncoder;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transform {
    Original,
    Resize,
    Jpeg,
    Flip,
    Blur,
    Center,
}
pub const TRANSFORMS: [Transform; 6] = [
    Transform::Original,
    Transform::Resize,
    Transform::Jpeg,
    Transform::Flip,
    Transform::Blur,
    Transform::Center,
];

pub struct StabilityReport {
    pub model_name: String,
    pub scores: Vec<(Transform, f32, usize)>,
}

impl StabilityReport {
    pub fn spread(&self) -> f32 {
        let (min, max) = self
            .scores
            .iter()
            .fold((1f32, 0f32), |(lo, hi), &(_, s, _)| (lo.min(s), hi.max(s)));
        max - min
    }
}

fn transform(image: &RgbImage, mode: Transform) -> Result<RgbImage, String> {
    let (w, h) = image.dimensions();
    match mode {
        Transform::Original => Ok(image.clone()),
        Transform::Resize => Ok(imageops::resize(
            image,
            (w - w.div_ceil(4)).max(1),
            (h - h.div_ceil(4)).max(1),
            FilterType::Triangle,
        )),
        Transform::Flip => Ok(imageops::flip_horizontal(image)),
        Transform::Blur => Ok(imageops::blur(image, 1.0)),
        Transform::Center => {
            let (cw, ch) = (w - w / 10, h - h / 10);
            Ok(imageops::crop_imm(image, (w - cw) / 2, (h - ch) / 2, cw, ch).to_image())
        }
        Transform::Jpeg => {
            let mut data = Vec::new();
            JpegEncoder::new_with_quality(&mut data, 80)
                .encode_image(image)
                .map_err(|e| e.to_string())?;
            image::load_from_memory_with_format(&data, image::ImageFormat::Jpeg)
                .map(image::DynamicImage::into_rgb8)
                .map_err(|e| e.to_string())
        }
    }
}

pub fn stability(
    img: &RgbaImageBuffer,
    preset: AiModelPreset,
    custom: Option<&Path>,
    opts: InferenceOptions,
    mut progress: impl FnMut(usize, usize) -> bool,
) -> Result<StabilityReport, String> {
    let rgb = rgba_buffer_to_rgb_image(img)?;
    let mut scores = Vec::new();
    let mut model_name = String::new();
    for (i, mode) in TRANSFORMS.iter().copied().enumerate() {
        if !progress(i, TRANSFORMS.len()) {
            return Err("Cancelled".into());
        }
        let variant;
        let input = if mode == Transform::Original {
            img
        } else {
            let rgba = image::DynamicImage::ImageRgb8(transform(&rgb, mode)?).into_rgba8();
            variant = RgbaImageBuffer {
                width: rgba.width(),
                height: rgba.height(),
                pixels: rgba.into_raw(),
            };
            &variant
        };
        let output = run_onnx_ai_inference(input, preset, custom, opts)?;
        if i == 0 {
            model_name = output.model_name.clone();
        }
        if output.model_name != model_name || !(0.0..=1.0).contains(&output.ai_probability) {
            return Err("Inconsistent backend or invalid score. Retry with CPU.".into());
        }
        scores.push((mode, output.ai_probability, output.tta_crops));
    }
    Ok(StabilityReport { model_name, scores })
}

/// A cell's vote is computed on its own model's reference scale. Never
/// pool maxima across different positions or use face-only detector scores.
pub struct ModelMap {
    pub impact: RegionImpact,
    pub local: Vec<f32>,
    pub expanded: Vec<f32>,
    pub background: f32,
}

/// Align votes with the one decimal place shown to the user.
pub fn score_points(score: f32) -> f32 {
    (score * 1000.).round() / 10.
}
fn drop_points(before: f32, after: f32) -> f32 {
    ((before * 1000.).round() - (after * 1000.).round()) / 10.
}

impl ModelMap {
    pub fn drop_at(&self, i: usize) -> f32 {
        drop_points(self.impact.baseline, self.impact.cells[i].score)
    }
    pub fn supports_edit(&self, i: usize) -> bool {
        score_points(self.impact.baseline) < 65.
            && score_points(self.background) <= 35.
            && score_points(self.local[i]) >= 80.
            && score_points(self.expanded[i]) >= 65.
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Agreement {
    None,
    One,
    Multiple,
    Split,
}
pub fn agreement(votes: impl Iterator<Item = i8>) -> Agreement {
    let (up, down) = votes.fold((0, 0), |(up, down), v| {
        (up + usize::from(v > 0), down + usize::from(v < 0))
    });
    match (up, down) {
        (0, _) => Agreement::None,
        (_, 1..) => Agreement::Split,
        (1, 0) => Agreement::One,
        _ => Agreement::Multiple,
    }
}

pub fn at_cell(maps: &[ModelMap], i: usize, edit: bool) -> Agreement {
    agreement(maps.iter().map(|m| {
        if edit {
            if m.supports_edit(i) {
                1
            } else if score_points(m.local[i]) <= 25. && score_points(m.expanded[i]) <= 35. {
                -1
            } else {
                0
            }
        } else {
            let d = m.drop_at(i);
            if d >= 1.0 {
                1
            } else if d <= -1.0 {
                -1
            } else {
                0
            }
        }
    }))
}

// Crop the same position twice, at the cell's size and with additional context.
// Shift the larger window inwards at a border instead of padding it.
fn window(start: u32, len: u32, limit: u32) -> (u32, u32) {
    let size = (len + len / 2).min(limit);
    (
        start.saturating_sub((size - len) / 2).min(limit - size),
        size,
    )
}

const IMAGE_MODELS: [AiModelPreset; 4] = [
    AiModelPreset::Frontier2026Fp16,
    AiModelPreset::CommunityForensicsViT,
    AiModelPreset::DistilledInt8,
    AiModelPreset::AiDeepfakeReal3Class,
];

fn suitable(p: AiModelPreset) -> bool {
    IMAGE_MODELS.contains(&p)
}

pub fn available_models() -> Vec<AiModelPreset> {
    IMAGE_MODELS
        .into_iter()
        .filter(|&p| is_model_installed(p, None))
        .collect()
}

pub fn scan_model(
    img: &RgbaImageBuffer,
    preset: AiModelPreset,
    opts: InferenceOptions,
    mut progress: impl FnMut(usize, usize) -> bool,
) -> Result<ModelMap, String> {
    if !suitable(preset) || img.width.min(img.height) < 128 {
        return Err(
            "Use a supported image model and an image of at least 128 × 128 pixels.".into(),
        );
    }
    let impact = run_region_impact(img, preset, None, opts, |i, n| progress(i, n + 2))?;
    let n = impact.cells.len();
    let path = model_file_path(preset, None).ok_or("Missing model")?;
    let rgb = rgba_buffer_to_rgb_image(img)?;
    let cfg = preprocess_config(preset);
    let mut scores = |expanded: bool| -> Result<Vec<f32>, String> {
        if !progress(n + usize::from(expanded), n + 2) {
            return Err("Cancelled".into());
        }
        let mut inputs = Vec::with_capacity(n);
        for c in &impact.cells {
            let ((x, w), (y, h)) = if expanded {
                (
                    window(c.x, c.width, img.width),
                    window(c.y, c.height, img.height),
                )
            } else {
                ((c.x, c.width), (c.y, c.height))
            };
            let crop = imageops::crop_imm(&rgb, x, y, w, h).to_image();
            let view = build_primary_view(&crop, cfg);
            inputs.push(rgb_to_nchw_tensor(&view, cfg));
        }
        // Keep global and local batches separate, as in the main ensemble.
        let primary = rgb_to_nchw_tensor(&build_primary_view(&rgb, cfg), cfg);
        let (_, local, backend) = acceleration::classify(opts, preset, &path, &[primary], &inputs)?;
        if !impact.model_name.starts_with(&format!("[{backend}]")) {
            return Err("Backend changed mid-scan. Retry with CPU.".into());
        }
        if local.len() != n || local.iter().any(|x| !(0.0..=1.0).contains(&x.0)) {
            return Err("Invalid region scores".into());
        }
        Ok(local.into_iter().map(|v| v.0).collect())
    };
    let local = scores(false)?;
    let expanded = scores(true)?;
    let background = compute_median_f32(&local).ok_or("Empty region list")?;
    Ok(ModelMap {
        impact,
        local,
        expanded,
        background,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variants_preserve_source_and_use_their_own_geometry() {
        let image = RgbImage::from_fn(40, 20, |x, y| Rgb([x as u8 * 4, y as u8, 155]));
        let source = image.clone();
        for mode in TRANSFORMS {
            let copy = transform(&image, mode).unwrap();
            assert_eq!(image, source);
            match mode {
                Transform::Resize => assert_eq!(copy.dimensions(), (30, 15)),
                Transform::Center => assert_eq!(copy.get_pixel(0, 0), source.get_pixel(2, 1)),
                Transform::Flip => assert_eq!(copy.get_pixel(0, 0), source.get_pixel(39, 0)),
                _ => assert_eq!(copy.dimensions(), source.dimensions()),
            }
        }
    }

    #[test]
    fn disagreements_are_not_counted_as_consensus() {
        assert_eq!(agreement([1, 1, -1].into_iter()), Agreement::Split);
        assert_eq!(agreement([1, 0, 1].into_iter()), Agreement::Multiple);
        assert_eq!(agreement([0, 1, 0].into_iter()), Agreement::One);
        assert_eq!(agreement([0, -1, -1].into_iter()), Agreement::None);
        assert!(!suitable(AiModelPreset::DeepfakeV2Int8));
        assert_eq!(window(0, 32, 128), (0, 48));
        assert_eq!(window(96, 32, 128), (80, 48));
    }

    #[test]
    fn local_repainting_needs_low_background_scores_and_a_second_scale() {
        let mut m = ModelMap {
            impact: RegionImpact {
                model_name: "a".into(),
                width: 400,
                height: 400,
                columns: 1,
                rows: 1,
                baseline: 0.2,
                cells: vec![],
            },
            local: vec![0.95],
            expanded: vec![0.77],
            background: 0.15,
        };
        assert!(m.supports_edit(0));
        m.local[0] = 0.796;
        assert!(!m.supports_edit(0));
        m.local[0] = 0.79999;
        assert!(m.supports_edit(0));
        m.expanded[0] = 0.12;
        assert!(!m.supports_edit(0));
        m.expanded[0] = 0.95;
        m.background = 0.7;
        assert!(!m.supports_edit(0));
        m.background = 0.1;
        m.impact.baseline = 0.9;
        assert!(!m.supports_edit(0));
    }

    #[test]
    fn displayed_changes_match_heatmap_cutoff() {
        assert_eq!(drop_points(0.50, 0.49), 1.);
        assert_eq!(drop_points(0.4902, 0.5003), -1.);
        assert_eq!(drop_points(0.5002, 0.4906), 0.9);
    }

    #[test]
    #[ignore = "needs cached models, LOVELY_TEST_IMAGES and optionally LOVELY_TEST_APP"]
    fn offline_review_suite() {
        let opts = InferenceOptions {
            backend: if std::env::var_os("LOVELY_TEST_APP").is_some() {
                InferenceBackend::Auto
            } else {
                InferenceBackend::Cpu
            },
            tta: true,
            ..Default::default()
        };
        let models = available_models().into_iter().take(2).collect::<Vec<_>>();
        assert_eq!(models.len(), 2);
        for path in std::env::split_paths(&std::env::var_os("LOVELY_TEST_IMAGES").unwrap()) {
            let im = image::open(&path).unwrap().into_rgba8();
            let img = RgbaImageBuffer::from_raw(im.width(), im.height(), im.into_raw()).unwrap();
            let source = img.clone();
            let mut maps = Vec::new();
            for &p in &models {
                let scores = stability(&img, p, None, opts, |_, _| true).unwrap();
                let map = scan_model(&img, p, opts, |_, _| true).unwrap();
                assert_eq!(scores.scores.len(), 6);
                assert_eq!(map.impact.cells.len(), 16);
                assert!((scores.scores[0].1 - map.impact.baseline).abs() < 0.002);
                assert_eq!(map.expanded.len(), 16);
                assert_eq!(map.local.len(), 16);
                eprintln!(
                    "{:?} {} scores {:?} background {:.3}",
                    path.file_name(),
                    scores.model_name,
                    scores.scores,
                    map.background
                );
                maps.push(map);
            }
            for edit in [false, true] {
                let counts = (0..16).map(|i| at_cell(&maps, i, edit)).collect::<Vec<_>>();
                eprintln!("local={edit} {counts:?}");
            }
            assert_eq!(source, img);
        }
    }
}
