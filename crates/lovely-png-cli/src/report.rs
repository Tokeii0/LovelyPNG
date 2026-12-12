use crate::commands::{analyze, base_name, safe_name};
use crate::{load::load, write_file, Options};
use lovely_png_core::answer_report::{
    answer_question_from_report, build_answer_reports, evidence_images_for_report,
    AnswerReportLayout,
};
use lovely_png_core::downscale_rgba_fast;
use serde_json::{json, Value};
use std::path::Path;

pub fn report(options: &Options) -> Result<Value, String> {
    let layout_name = options.get("layout").unwrap_or("single");
    let layout = match layout_name {
        "single" => AnswerReportLayout::SingleFile,
        "per-image" => AnswerReportLayout::OneFilePerQuestion,
        _ => return Err("--layout must be single or per-image".into()),
    };
    let out = Path::new(options.need("out")?);
    let title = options.get("title").unwrap_or("report");
    let zh = options.chinese();
    let inputs = options.images()?;
    let mut files = Vec::new();
    let mut questions = Vec::new();
    // Cap retained RGBA previews at 128 MB, including the evidence overlays.
    let mut pixels_left = 32_000_000usize;
    for (i, path) in inputs.iter().enumerate() {
        let image = load(Path::new(path)).map_err(|e| format!("{path}: {e}"))?;
        let report = analyze(&image, path);
        let evidence = evidence_images_for_report(&image.rgba, &report, zh);
        let preview = downscale_rgba_fast(&image.rgba, 1280);
        drop(image);
        if layout == AnswerReportLayout::SingleFile {
            let pixels = (preview.pixels.len()
                + evidence.iter().map(|e| e.image.pixels.len()).sum::<usize>())
                / 4;
            pixels_left = pixels_left.checked_sub(pixels).ok_or("Combined preview budget exceeded (32 MP); use --layout per-image or a smaller batch")?;
        }
        questions.push(answer_question_from_report(
            (i + 1) as u32,
            base_name(path),
            &report,
            Some(preview),
            evidence,
            zh,
        ));
        if layout == AnswerReportLayout::SingleFile && i + 1 < inputs.len() {
            continue;
        }
        for (name, data) in
            build_answer_reports(&questions, layout, title, zh).map_err(|e| e.to_string())?
        {
            let path = match layout {
                AnswerReportLayout::SingleFile => out.to_owned(),
                AnswerReportLayout::OneFilePerQuestion => out.join(safe_name(&name)),
            };
            write_file(&path, &data)?;
            files.push(path);
        }
        questions.clear();
    }
    Ok(json!({"layout":layout_name,"files":files,"image_count":inputs.len()}))
}
