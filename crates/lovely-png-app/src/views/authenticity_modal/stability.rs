use super::review_job::{metric_row, ReviewJob};
use super::*;
use crate::onnx_ai::{
    self,
    review::{stability, StabilityReport, Transform},
    AiModelPreset,
};
use crate::views::expert_mode::onnx_preset_chip_labels;

#[derive(Default)]
pub(super) struct StabilityPanel {
    source: Option<(u64, u64, String)>,
    preset: Option<AiModelPreset>,
    job: ReviewJob<StabilityReport>,
}
fn label(mode: Transform, lang: Lang) -> &'static str {
    match mode {
        Transform::Original => tr(lang, "原图", "Original"),
        Transform::Resize => tr(lang, "缩放到 75%", "Resize to 75%"),
        Transform::Jpeg => tr(
            lang,
            "JPEG 重新编码 · 质量 80",
            "JPEG re-encode · quality 80",
        ),
        Transform::Flip => tr(lang, "水平翻转", "Horizontal flip"),
        Transform::Blur => tr(lang, "轻微模糊 · 1 像素", "Blur · 1 pixel"),
        Transform::Center => tr(lang, "保留中心 90% 宽高", "Keep central 90% of each side"),
    }
}

impl AuthenticityModalView {
    fn start_stability(&mut self, preset: AiModelPreset, cx: &mut Context<Self>) {
        let store = self.store.read(cx);
        let opts = store.prefs.ai_inference_options();
        let lang = store.prefs.lang;
        let path = store.prefs.ai_custom_model_path.clone();
        let Some(image) = self.current_pixels(cx) else {
            self.stability.job.error =
                Some(tr(lang, "图片无法解码", "Could not decode image").into());
            cx.notify();
            return;
        };
        self.stability.job = ReviewJob::start(
            cx,
            |view| &mut view.stability.job,
            move |progress| {
                stability(&image, preset, path.as_deref(), opts, |done, total| {
                    progress(
                        done,
                        total,
                        label(onnx_ai::review::TRANSFORMS[done], lang).to_string(),
                    )
                })
            },
        );
        cx.notify();
    }

    pub(super) fn render_stability(
        &mut self,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let store = self.store.read(cx);
        let Some(tab) = store.active_tab() else {
            return div();
        };
        let key = (
            tab.id,
            tab.content_revision,
            store.prefs.ai_neural_config_key(),
        );
        let presets = onnx_ai::cached_runnable_presets(store.prefs.ai_custom_model_path.as_deref());
        if self.stability.source.as_ref() != Some(&key) {
            self.stability = StabilityPanel {
                source: Some(key),
                preset: Some(store.prefs.ai_model_preset),
                ..Default::default()
            };
        }
        let panel = &self.stability;
        let mut body=div().flex().flex_col().gap(px(12.)).w_full().text_xs().text_color(theme.text_secondary)
            .child(section_heading(IconName::Activity,theme.accent,tr(lang,"图片处理会改变模型判断吗？","How sensitive is this model to image processing?"),None,theme))
            .child(tr(lang,"用同一模型分别检测原图和五个独立副本。只改变一项处理，不覆盖原文件，也不把副本当作多模型证据。",
                "Compare the original with five independent variations. Each changes one property. The file and the report stay unchanged."));
        let Some(preset) = panel
            .preset
            .filter(|p| presets.contains(p))
            .or_else(|| presets.first().copied())
            .filter(|_| onnx_ai::is_runtime_installed())
        else {
            return body.child(tr(
                lang,
                "请先在「AI 模型」下载运行库和模型。",
                "First download the runtime and a detector under AI.",
            ));
        };
        let mut picker = div().flex().flex_wrap().items_center().gap(px(5.));
        for (i, p) in presets.into_iter().enumerate() {
            picker = picker.child(
                segmented_pill_item(
                    ("stability-model", i),
                    onnx_preset_chip_labels(p, lang).0,
                    p == preset,
                    theme,
                )
                .px(px(8.))
                .on_click(cx.listener(move |this, _, _, cx| {
                    if preset != p {
                        this.stability.preset = Some(p);
                        this.stability.job = Default::default();
                        cx.notify();
                    }
                })),
            );
        }
        if !panel.job.running() {
            picker = picker.child(
                compact_button_with_icon(
                    "test-stability",
                    IconName::Play,
                    tr(lang, "开始测试", "Run test"),
                    ButtonVariant::Primary,
                    false,
                    theme,
                )
                .on_click(cx.listener(move |this, _, _, cx| this.start_stability(preset, cx))),
            );
        }
        body = body.child(picker);
        let Some(result) = &panel.job.result else {
            let mut chart = section_card(theme).child(section_heading(
                IconName::Layers,
                theme.info,
                tr(lang, "对照项目", "Test cases"),
                None,
                theme,
            ));
            for mode in onnx_ai::review::TRANSFORMS {
                chart = chart.child(
                    div()
                        .text_color(theme.text_primary)
                        .child(label(mode, lang)),
                );
            }
            return body
                .child(panel.job.status(lang, theme, cx, |v| &mut v.stability.job))
                .child(chart);
        };
        let base = result.scores[0].1;
        let range = result.spread() * 100.;
        let max = result
            .scores
            .iter()
            .skip(1)
            .max_by(|a, b| (a.1 - base).abs().total_cmp(&(b.1 - base).abs()))
            .unwrap();
        let mut chart = section_card(theme).child(section_heading(
            IconName::Activity,
            theme.info,
            result.model_name.clone(),
            Some(pill_badge(
                tr(lang, "分数 · 与原图相比", "Score · vs original"),
                theme.slate_badge_bg,
                theme.slate_badge_fg,
            )),
            theme,
        ));
        for &(mode, score, crops) in &result.scores {
            let delta = ((score * 1000.).round() - (base * 1000.).round()) / 10.;
            chart = chart.child(metric_row(
                match lang {
                    Lang::Zh => format!("{} · {crops} 视图", label(mode, lang)),
                    Lang::En => format!("{} · {crops} view(s)", label(mode, lang)),
                },
                score,
                if mode == Transform::Original {
                    tr(lang, "基准", "Reference").into()
                } else {
                    format!("{delta:+.1}")
                },
                theme,
            ));
        }
        if result.scores.iter().any(|v| v.2 != result.scores[0].2) {
            chart = chart.child(tr(lang,
                "部分副本的尺寸跨过了模型的多视图采样门槛。分差同时反映图片处理和采样方式的变化。关闭多裁切后可以用单视图复测。",
                "Resizing changed the number of sampled views. Differences reflect both image processing and sampling. Disable multi-crop for a single-view test."));
        }
        let largest = label(max.0, lang);
        let note = if range < 0.1 {
            tr(
                lang,
                "这组处理下几乎没有变化。",
                "Little change in this test.",
            )
            .to_string()
        } else {
            let diff = (max.1 - base).abs() * 100.;
            match lang {
                Lang::Zh=>format!("最高和最低相差 {range:.1} 分。「{largest}」的影响最大，与原图相差 {diff:.1} 分。"),
                Lang::En=>format!("Range {range:.1} points. {largest} changed the score most, by {diff:.1} points."),
            }
        };
        body.child(chart).child(div().font(ui_font_semibold()).text_color(theme.text_primary).child(note))
            .child(if range>=20. {tr(lang,"分数波动较大。建议找未压缩的原文件，再对比其他模型。变化本身不能证明图片真假。",
                "Large variation. Check the uncompressed original and another model. Variation does not establish authenticity.")}
                else{tr(lang,"这些处理仅用于观察模型的敏感程度。分数稳定也不能证明结论正确。",
                    "This measures sensitivity to these changes only. Stable scores do not establish accuracy.")})
    }
}
