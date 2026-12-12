//! On-demand sensitivity of one classifier to a soft blur in each image region.
//! These measurements never participate in detection or ensemble voting.
use super::*;

#[derive(Clone, Debug)]
pub struct RegionImpact {
    pub model_name: String,
    pub baseline: f32,
    pub width: u32,
    pub height: u32,
    pub columns: usize,
    pub rows: usize,
    pub cells: Vec<ImpactCell>,
}

#[derive(Clone, Debug)]
pub struct ImpactCell {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    /// Whole-image score after softening only this cell. A positive
    /// baseline - score means the classifier's score went down.
    pub score: f32,
    /// Bounded preview taken from the same softened patch the model saw.
    pub blurred: RgbaImageBuffer,
}

pub fn run_region_impact(
    img: &RgbaImageBuffer,
    preset: AiModelPreset,
    custom_path: Option<&Path>,
    options: InferenceOptions,
    progress: impl FnMut(usize, usize) -> bool,
) -> Result<RegionImpact, String> {
    if !is_runtime_installed() || !is_model_installed(preset, custom_path) {
        return Err("Download the runtime and select an installed model first.".into());
    }
    let path = model_file_path(preset, custom_path).ok_or("No model path selected.")?;
    let cfg = preprocess_config(preset);
    let name = resolve_model_display_name(preset, &path);
    let rgb = rgba_buffer_to_rgb_image(img)?;
    scan(rgb, &name, progress, |image| {
        // Score each variant in its own ordinary global batch. Combining
        // variants would change the activation scale of dynamic INT8 models.
        let (_, tensors) = build_tta_nchw_tensors(image, options.tta, cfg);
        let (scores, _, backend) = acceleration::classify(options, preset, &path, &tensors, &[])?;
        if scores.len() != tensors.len()
            || scores.is_empty()
            || scores
                .iter()
                .any(|(ai, real, _)| !(0.0..=1.0).contains(ai) || !(0.0..=1.0).contains(real))
        {
            return Err("Invalid ONNX view scores during region analysis.".into());
        }
        Ok((average_global_scores(&scores).0, backend))
    })
}

fn scan(
    mut rgb: RgbImage,
    name: &str,
    mut progress: impl FnMut(usize, usize) -> bool,
    mut infer: impl FnMut(&RgbImage) -> Result<(f32, String), String>,
) -> Result<RegionImpact, String> {
    let (width, height) = rgb.dimensions();
    let columns = width.min(4) as usize;
    let rows = height.min(4) as usize;
    let total = columns * rows;
    let (baseline, backend) = infer(&rgb)?;
    if !(0.0..=1.0).contains(&baseline) {
        return Err("Invalid baseline score during region analysis.".into());
    }
    let mut cells = Vec::with_capacity(total);
    // Round shared edges once, so odd dimensions leave no gaps or overlaps.
    let edge = |i: usize, n: usize, size: u32| (i as u64 * u64::from(size) / n as u64) as u32;
    for row in 0..rows {
        let y = edge(row, rows, height);
        let h = edge(row + 1, rows, height) - y;
        for col in 0..columns {
            if !progress(cells.len(), total) {
                return Err("Region analysis cancelled.".into());
            }
            let x = edge(col, columns, width);
            let w = edge(col + 1, columns, width) - x;
            let original = imageops::crop_imm(&rgb, x, y, w, h).to_image();
            soften_cell(&mut rgb, x, y, &original);
            let (score, actual_backend) = infer(&rgb)?;
            let blurred = patch_preview(&rgb, x, y, w, h);
            imageops::replace(&mut rgb, &original, x.into(), y.into());
            if backend != actual_backend {
                return Err(format!(
                    "Inference backend changed from {backend} to {actual_backend}. Retry region analysis with a fixed backend."
                ));
            }
            if !(0.0..=1.0).contains(&score) {
                return Err("Invalid model score during region analysis.".into());
            }
            cells.push(ImpactCell {
                x,
                y,
                width: w,
                height: h,
                score,
                blurred,
            });
        }
    }
    Ok(RegionImpact {
        model_name: format!("[{backend}] {name}"),
        baseline,
        width,
        height,
        columns,
        rows,
        cells,
    })
}

fn patch_preview(image: &RgbImage, x: u32, y: u32, w: u32, h: u32) -> RgbaImageBuffer {
    let patch = imageops::crop_imm(image, x, y, w, h);
    let scale = (144.0 / w.max(h) as f32).min(1.0);
    let width = ((w as f32 * scale).round() as u32).max(1);
    let height = ((h as f32 * scale).round() as u32).max(1);
    let small = imageops::thumbnail(&*patch, width, height);
    let rgba = image::DynamicImage::ImageRgb8(small).into_rgba8();
    RgbaImageBuffer {
        width,
        height,
        pixels: rgba.into_raw(),
    }
}

/// Suppress fine detail without introducing a solid patch or hard seam.
/// Only the current cell needs a backup and interpolation buffers.
fn soften_cell(rgb: &mut RgbImage, x: u32, y: u32, original: &RgbImage) {
    let (w, h) = original.dimensions();
    let reduction = w.max(h).div_ceil(12).max(4);
    let low = imageops::resize(
        original,
        w.div_ceil(reduction),
        h.div_ceil(reduction),
        FilterType::Triangle,
    );
    let soft = imageops::resize(&low, w, h, FilterType::Triangle);
    let feather = (w.min(h) as f32 / 10.0).max(1.0);
    for (i, j, blurred) in soft.enumerate_pixels() {
        let distance = (i + 1).min(w - i).min(j + 1).min(h - j);
        let t = (distance as f32 / feather).min(1.0);
        let blend = t * t * (3.0 - 2.0 * t);
        let pixel = rgb.get_pixel_mut(x + i, y + j);
        for (channel, target) in pixel.0.iter_mut().zip(blurred.0) {
            let source = f32::from(*channel);
            *channel = (source + (f32::from(target) - source) * blend).round() as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn impact_covers_odd_and_tiny_images_once_in_row_order() {
        for (w, h) in [(19, 25), (1, 1), (2, 11), (17, 3)] {
            let rgb = RgbImage::from_pixel(w, h, Rgb([12, 40, 182]));
            let mut progress = Vec::new();
            let result = scan(
                rgb.clone(),
                "test",
                |done, total| {
                    progress.push((done, total));
                    true
                },
                |image| {
                    assert_eq!(image, &rgb);
                    Ok((0.4, "CPU".into()))
                },
            )
            .unwrap();
            let count = (w.min(4) * h.min(4)) as usize;
            assert_eq!(result.cells.len(), count);
            assert_eq!(progress, (0..count).map(|n| (n, count)).collect::<Vec<_>>());
            let mut coverage = vec![0; (w * h) as usize];
            let mut previous = None;
            for cell in result.cells {
                assert!(cell.width > 0 && cell.height > 0);
                assert!(cell.x + cell.width <= w && cell.y + cell.height <= h);
                assert!(previous < Some((cell.y, cell.x)));
                previous = Some((cell.y, cell.x));
                for y in cell.y..cell.y + cell.height {
                    for x in cell.x..cell.x + cell.width {
                        coverage[(y * w + x) as usize] += 1;
                    }
                }
            }
            assert!(coverage.iter().all(|&n| n == 1));
        }
    }

    #[test]
    fn impact_restores_each_patch_before_the_next_prediction() {
        let rgb = RgbImage::from_fn(128, 128, |x, y| {
            Rgb([if (x + y) % 2 == 0 { 0 } else { 255 }; 3])
        });
        let mut n = 0;
        let result = scan(
            rgb.clone(),
            "test",
            |_, _| true,
            |variant| {
                let expected = n;
                n += 1;
                for (x, y, p) in variant.enumerate_pixels() {
                    let here = (y / 32) * 4 + x / 32 + 1;
                    if here != expected {
                        assert_eq!(p, rgb.get_pixel(x, y));
                    }
                }
                let score = if variant.get_pixel(80, 48)[0] == 0 {
                    0.9
                } else {
                    0.1
                };
                Ok((score, "CUDA".into()))
            },
        )
        .unwrap();
        assert_eq!(n, 17);
        assert_eq!(result.baseline, 0.9);
        assert_eq!(result.model_name, "[CUDA] test");
        for (i, cell) in result.cells.iter().enumerate() {
            assert_eq!(cell.score, if i == 6 { 0.1 } else { 0.9 });
            assert_eq!(cell.blurred.width, 32);
            assert_ne!(cell.blurred.pixels[0], 0);
            assert_eq!(cell.blurred.pixels[3], 255);
        }
    }

    #[test]
    fn impact_never_returns_partial_or_incomparable_results() {
        let mut calls = 0;
        let cancelled = scan(
            RgbImage::new(9, 9),
            "test",
            |done, _| done < 2,
            |_| {
                calls += 1;
                Ok((0.2, "CPU".into()))
            },
        );
        assert!(cancelled.unwrap_err().contains("cancelled"));
        assert_eq!(calls, 3);
        for (score, backend) in [(0.3, "GPU → CPU"), (f32::NAN, "CUDA"), (1.1, "CUDA")] {
            let mut baseline = Some((0.4, "CUDA".to_owned()));
            let result = scan(
                RgbImage::new(9, 9),
                "test",
                |_, _| true,
                |_| {
                    Ok(baseline
                        .take()
                        .unwrap_or_else(|| (score, backend.to_owned())))
                },
            );
            assert!(result.is_err());
        }
    }

    #[test]
    #[ignore = "requires cached ONNX models and LOVELY_TEST_IMAGES, plus LOVELY_TEST_APP to use GPU"]
    fn offline_region_impact() {
        let paths = std::env::var_os("LOVELY_TEST_IMAGES").expect("Set LOVELY_TEST_IMAGES");
        let preset = cached_runnable_presets(None)
            .into_iter()
            .next()
            .expect("Install a model");
        let options = InferenceOptions {
            backend: if std::env::var_os("LOVELY_TEST_APP").is_some() {
                InferenceBackend::Auto
            } else {
                InferenceBackend::Cpu
            },
            tta: true,
            ..Default::default()
        };
        for path in std::env::split_paths(&paths) {
            let rgba = image::open(&path).unwrap().into_rgba8();
            let image =
                RgbaImageBuffer::from_raw(rgba.width(), rgba.height(), rgba.into_raw()).unwrap();
            let original = run_onnx_ai_inference(&image, preset, None, options).unwrap();
            let impact = run_region_impact(&image, preset, None, options, |_, _| true).unwrap();
            assert_eq!(original.model_name, impact.model_name);
            assert!((original.ai_probability - impact.baseline).abs() < 0.002);
            assert_eq!(
                impact.cells.len(),
                (image.width.min(4) * image.height.min(4)) as usize
            );
            let scores: Vec<_> = impact.cells.iter().map(|c| c.score).collect();
            eprintln!(
                "{:?} {} baseline={:.6} blurred={scores:?}",
                path.file_name(),
                impact.model_name,
                impact.baseline
            );
        }
    }
}
