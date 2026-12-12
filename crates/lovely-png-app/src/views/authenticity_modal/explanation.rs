//! A short guide to the current verdict. Keep screening thresholds separate from the verdict.
use super::review_job::metric_row;
use super::*;
use lovely_png_core::{AiEvidenceKind, AiEvidenceStrength};

impl AuthenticityModalView {
    pub(super) fn render_explanation(
        &self,
        report: &AuthenticityReport,
        status: &EnsembleModalStatus,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let ai = &report.ai_report;
        let ensemble = report.neural_ensemble.as_ref();
        let options = self.store.read(cx).prefs.ai_inference_options();
        let screenshot = ai
            .evidence
            .iter()
            .any(|e| e.kind == AiEvidenceKind::Screenshot);
        let disagreement = ensemble.is_some_and(|e| e.max_model_spread >= 0.25);
        let summary = match lang {
            Lang::Zh => &ai.summary_zh,
            Lang::En => &ai.summary_en,
        };
        let verdict = match lang {
            Lang::Zh => ai.verdict.label_zh(),
            Lang::En => ai.verdict.label_en(),
        };
        let mut intro = section_card(theme)
            .child(section_heading(
                IconName::Scan,
                theme.accent,
                verdict,
                None,
                theme,
            ))
            .child(div().text_color(theme.text_primary).child(summary.clone()));
        let advice = if ai.has_hard_evidence {
            tr(lang,"先查生成记录、水印或凭证的具体内容。来源标记可能随文件复制，无法单独确定哪些像素经过编辑。","Inspect the generation record, watermark or credential first. A copied tag cannot establish which pixels changed.")
        } else if screenshot || ai.scores.is_graphic_or_low_color {
            tr(lang,"截图、文字与大面积纯色可能影响模型。可在「框选 / 截图」中只测画面主体，再对比整图。截屏时间无法说明画面内容的来源。","Text and flat colors can affect the score. Compare the content alone with the full screenshot. Capture time cannot establish where the content came from.")
        } else if disagreement {
            tr(lang,"模型对这张图的判断分散。先看共识热图，再用稳定性测试检查压缩或缩放对分数的影响。","Scores vary across models. Check the consensus map and test sensitivity to compression or resizing.")
        } else if ai
            .evidence
            .iter()
            .any(|e| e.kind == AiEvidenceKind::CameraExif)
        {
            tr(lang,"保留相机原文件，和转发版本分别检测。相机信息能辅助追溯来源，也可能在编辑后保留。","Compare the original camera file with any shared copy. Camera metadata can survive editing.")
        } else {
            tr(lang,"优先用原文件复核。仅凭一个高分或缺少拍摄信息，无法确认图片由 AI 生成。","Check the original file first. A high score or missing camera metadata alone cannot confirm AI generation.")
        };
        intro = intro.child(advice);
        let mut body = div()
            .flex()
            .flex_col()
            .gap(px(12.))
            .w_full()
            .text_xs()
            .text_color(theme.text_secondary)
            .child(intro);
        let mut evidence = section_card(theme).child(section_heading(
            IconName::Layers,
            theme.info,
            tr(lang, "哪些线索影响了判断？", "Which signals mattered?"),
            None,
            theme,
        ));
        let mut items: Vec<_> = ai
            .evidence
            .iter()
            .filter(|e| e.kind != AiEvidenceKind::NeuralModel)
            .collect();
        items.sort_by_key(|e| match e.strength {
            AiEvidenceStrength::Conclusive => 0,
            AiEvidenceStrength::CounterEvidence => 1,
            AiEvidenceStrength::Strong => 2,
            AiEvidenceStrength::Moderate => 3,
            AiEvidenceStrength::Weak => 4,
        });
        if items.is_empty() {
            evidence = evidence.child(tr(
                lang,
                "没有可展示的独立线索，建议保留原文件以便比对。",
                "No independent signals to show. Keep the original for comparison.",
            ));
        }
        for e in items.into_iter().take(5) {
            let (title, why) = match lang {
                Lang::Zh => (&e.title_zh, &e.explain_zh),
                Lang::En => (&e.title_en, &e.explain_en),
            };
            let group = match e.strength {
                AiEvidenceStrength::Conclusive => tr(lang, "直接线索", "Direct signal"),
                AiEvidenceStrength::CounterEvidence => tr(lang, "降低疑虑", "Counterevidence"),
                AiEvidenceStrength::Strong => tr(lang, "较强线索", "Strong signal"),
                AiEvidenceStrength::Moderate => tr(lang, "辅助线索", "Supporting signal"),
                AiEvidenceStrength::Weak => tr(lang, "弱线索", "Weak signal"),
            };
            evidence = evidence.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(3.))
                    .child(
                        div()
                            .text_color(theme.text_primary)
                            .font(ui_font_semibold())
                            .child(format!("{group}  ·  {title}")),
                    )
                    .child(why.clone()),
            );
        }
        body = body.child(evidence);
        let mut models = section_card(theme).child(section_heading(
            IconName::Activity,
            theme.accent,
            tr(lang, "模型怎么看？", "What did the models find?"),
            None,
            theme,
        ));
        let mut screened = false;
        let mut row = |id: &str, name: &str, score: f32, face: bool| {
            let suffix = if let Some(threshold) = calibration::local_threshold(id, options) {
                screened = true;
                let result = if score >= threshold {
                    tr(lang, "达到筛查线", "Above cutoff")
                } else {
                    tr(lang, "低于筛查线", "Below cutoff")
                };
                format!("{result} {:.0}%", threshold * 100.)
            } else if face {
                tr(lang, "人脸专项", "Face specialist").into()
            } else {
                tr(lang, "整图原始分", "Raw score").into()
            };
            metric_row(name.to_owned(), score, suffix, theme)
        };
        if let Some(ens) = ensemble {
            models = models.child(match lang {
                Lang::Zh => ens.reason_zh.clone(),
                Lang::En => ens.reason_en.clone(),
            });
            for m in &ens.model_entries {
                models = models.child(row(
                    &m.model_id,
                    &m.model_name,
                    m.global_ai_prob,
                    m.specialty == ModelSpecialty::FaceDeepfake,
                ));
            }
            models=models.child(tr(lang,"图中是各模型的整图原始分。三分类原始分包含换脸，联合判断会分开考虑生成和换脸，人脸专项也单独解读。","Raw image scores are shown. Three-class scores include deepfakes. The ensemble separates synthesis from face manipulation and treats face specialists separately."));
        } else if let Some(m) = &ai.neural_result {
            models = models.child(row(&m.model_id, &m.model_name, m.ai_probability, false));
        } else {
            models = models.child(tr(
                lang,
                "这份报告还没有模型分数。可以用已安装的模型复核。",
                "No model scores yet. Run a review using the installed models.",
            ));
        }
        if screened {
            models=models.child(tr(lang,"本地筛查线来自你标注的样本，只提示是否需要复核，不改变上方结论。","Local cutoffs from your labels only flag items for review. They do not alter the verdict."));
        }
        let mut actions = div().flex().flex_wrap().gap(px(8.));
        let busy = status.running || status.download_state.is_downloading();
        actions = actions.child(
            compact_button_with_icon(
                "why-run",
                IconName::Play,
                tr(lang, "多模型复核", "Run ensemble"),
                ButtonVariant::SoftAccent,
                busy,
                theme,
            )
            .when(!busy, |btn| {
                btn.on_click(cx.listener(|this, _, _, cx| {
                    this.request_app_action(PendingAppAction::RunMultiModelEnsemble, cx)
                }))
            }),
        );
        if !busy && !crate::onnx_ai::is_recommended_ensemble_ready() {
            actions = actions.child(
                compact_button_with_icon(
                    "why-download",
                    IconName::Download,
                    tr(lang, "下载推荐组合", "Download bundle"),
                    ButtonVariant::Secondary,
                    false,
                    theme,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.request_app_action(PendingAppAction::DownloadRecommendedEnsembleBundle, cx)
                })),
            );
        }
        for (id, title, tab) in [
            (
                "why-select",
                tr(lang, "框选 / 截图", "Select region"),
                AuthenticityModalTab::Selection,
            ),
            (
                "why-map",
                tr(lang, "共识热图", "Consensus"),
                AuthenticityModalTab::Consensus,
            ),
            (
                "why-stable",
                tr(lang, "稳定性测试", "Stability"),
                AuthenticityModalTab::Stability,
            ),
            (
                "why-label",
                tr(lang, "反馈与校准", "Feedback"),
                AuthenticityModalTab::Calibration,
            ),
        ] {
            actions = actions.child(
                compact_button_with_icon(
                    id,
                    IconName::Scan,
                    title,
                    ButtonVariant::Secondary,
                    false,
                    theme,
                )
                .on_click(cx.listener(move |this, _, _, cx| this.switch_modal_tab(tab, cx))),
            );
        }
        if let Some(message) = status.error_text.as_ref().or(status.progress_text.as_ref()) {
            models = models.child(message.clone());
        }
        body.child(models.child(actions))
    }
}
