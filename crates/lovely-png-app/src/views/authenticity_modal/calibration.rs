//! Opt-in labels and on-device threshold previews for the built-in ONNX classifiers.
use super::*;
use crate::onnx_ai::{self, InferenceOptions};
use crate::views::expert_mode::onnx_preset_chip_labels;
use gpui::Task;
use std::collections::BTreeMap;

mod dataset;
use dataset::{fingerprint, profile, Dataset, Label, Scores, REFERENCE};

const CHOICES: [Label; 4] = [
    Label::Photo,
    Label::Screenshot,
    Label::Generated,
    Label::Edited,
];
const PAGE_SIZE: usize = 6;

pub(super) fn local_threshold(model_id: &str, options: InferenceOptions) -> Option<f32> {
    dataset::threshold(model_id, options)
}

fn label_name(label: Label, lang: Lang) -> &'static str {
    match label {
        Label::Photo => tr(lang, "相机实拍", "Camera photo"),
        Label::Screenshot => tr(lang, "非 AI 截图", "Non-AI screenshot"),
        Label::Generated => tr(lang, "AI 生成", "AI generated"),
        Label::Edited => tr(lang, "编辑 / 混合", "Edited / mixed"),
    }
}

#[derive(Default)]
pub(super) struct CalibrationPanel {
    source: Option<(u64, u64, String)>,
    digest: String,
    book: Dataset,
    evaluations: BTreeMap<String, dataset::Evaluation>,
    choice: Option<Label>,
    job: Option<Task<()>>,
    message: String,
    fault: Option<String>,
    page: usize,
    confirm_delete: Option<String>,
}

impl CalibrationPanel {
    fn refresh(&mut self, options: InferenceOptions) {
        self.evaluations = onnx_ai::BUILTIN_PRESETS
            .iter()
            .map(|&preset| {
                let key = profile(onnx_ai::preset_meta(preset).id, options);
                let rates = self.book.evaluation(&key);
                (key, rates)
            })
            .collect();
    }

    fn commit(&mut self, lang: Lang, edit: impl FnOnce(&mut Dataset)) {
        let mut book = self.book.clone();
        edit(&mut book);
        if let Err(e) = book.save(&self.book) {
            self.fault = Some(format!(
                "{} · {e}",
                tr(
                    lang,
                    "未保存，请重新打开反馈页",
                    "Not saved. Reopen Feedback"
                )
            ));
            return;
        }
        let reset = book.enabled.len() < self.book.enabled.len();
        self.book = book;
        self.evaluations.clear();
        self.confirm_delete = None;
        self.choice = self.book.samples.get(&self.digest).map(|s| s.label);
        self.message = if reset {
            tr(
                lang,
                "已保存，受影响的本地阈值已停用。",
                "Saved. Affected screening thresholds are now off.",
            )
        } else {
            tr(lang, "已保存到本机。", "Saved locally.")
        }
        .into();
    }
}

fn report_scores(report: &AuthenticityReport, options: InferenceOptions) -> Scores {
    let mut scores = Scores::new();
    let mut add = |id: &str, score: f32| {
        if (0.0..=1.0).contains(&score)
            && onnx_ai::BUILTIN_PRESETS
                .iter()
                .any(|&p| onnx_ai::preset_meta(p).id == id)
        {
            scores.insert(profile(id, options), score);
        }
    };
    if let Some(ensemble) = report.neural_ensemble.as_ref() {
        for entry in &ensemble.model_entries {
            add(&entry.model_id, entry.global_ai_prob);
        }
    } else if let Some(model) = report.ai_report.neural_result.as_ref() {
        add(&model.model_id, model.ai_probability);
    }
    scores
}

fn ratio((hits, n): (usize, usize)) -> String {
    if n == 0 {
        "—".into()
    } else {
        format!("{:.1}% ({hits}/{n})", 100. * hits as f32 / n as f32)
    }
}

fn stat_cell(text: impl Into<SharedString>) -> Div {
    div()
        .flex_1()
        .min_w_0()
        .whitespace_nowrap()
        .truncate()
        .child(text.into())
}

fn rate_cell(before: (usize, usize), after: (usize, usize), theme: &ThemeColors) -> Div {
    div()
        .flex()
        .flex_col()
        .flex_1()
        .min_w_0()
        .child(ratio(before))
        .when(before != after, |el| {
            el.child(
                div()
                    .text_color(theme.accent)
                    .child(format!("→ {}", ratio(after))),
            )
        })
}

impl AuthenticityModalView {
    pub(super) fn leave_calibration(&mut self) {
        self.calibration = Default::default();
    }

    fn init_feedback(&mut self, key: (u64, u64, String), lang: Lang, cx: &mut Context<Self>) {
        self.leave_calibration();
        self.calibration.source = Some(key);
        let Some(pixels) = self.current_pixels(cx) else {
            self.calibration.fault = Some(
                tr(
                    lang,
                    "无法解码当前图片。",
                    "Cannot decode the current image.",
                )
                .into(),
            );
            return;
        };
        self.calibration.job = Some(cx.spawn(async move |this, cx| {
            let (digest, book) = cx
                .background_executor()
                .spawn(async move { (fingerprint(&pixels), Dataset::load()) })
                .await;
            let _ = this.update(cx, |view, cx| {
                let panel = &mut view.calibration;
                panel.job = None;
                match book {
                    Ok(book) => {
                        panel.choice = book.samples.get(&digest).map(|s| s.label);
                        panel.digest = digest;
                        panel.book = book;
                    }
                    Err(e) => {
                        panel.fault = Some(format!(
                            "{} · {e}",
                            tr(
                                lang,
                                "本地记录无法读取，保留原文件。",
                                "Cannot read feedback. Original file kept."
                            )
                        ))
                    }
                }
                cx.notify();
            });
        }));
    }

    fn save_feedback(&mut self, lang: Lang, cx: &mut Context<Self>) {
        let panel = &self.calibration;
        let Some(label) = panel.choice else { return };
        if panel.job.is_some() || panel.digest.is_empty() {
            return;
        }
        let store = self.store.read(cx);
        let Some(tab) = store.active_tab() else {
            return;
        };
        let options = store.prefs.ai_inference_options();
        let config = store.prefs.ai_neural_config_key();
        if panel.source.as_ref() != Some(&(tab.id, tab.content_revision, config.clone())) {
            return;
        }
        let digest = panel.digest.clone();
        let mut scores = tab
            .authenticity_cache
            .as_ref()
            .filter(|cache| cache.neural_config_key == config && cache.neural_error.is_none())
            .map(|cache| report_scores(&cache.report, options))
            .unwrap_or_default();
        let old = panel.book.samples.get(&digest);
        let pending = onnx_ai::cached_runnable_presets(None)
            .into_iter()
            .filter(|&preset| {
                let key = profile(onnx_ai::preset_meta(preset).id, options);
                !scores.contains_key(&key) && old.is_none_or(|s| !s.scores.contains_key(&key))
            })
            .collect::<Vec<_>>();
        if label == Label::Edited || pending.is_empty() || !onnx_ai::is_runtime_installed() {
            self.calibration
                .commit(lang, |book| book.record(&digest, label, scores));
            cx.notify();
            return;
        }
        let Some(mut pixels) = self.current_pixels(cx) else {
            return;
        };
        let total = pending.len();
        self.calibration.job = Some(cx.spawn(async move |this, cx| {
            let mut failures = Vec::new();
            for (i, preset) in pending.into_iter().enumerate() {
                let name = onnx_preset_chip_labels(preset, lang).0;
                if this
                    .update(cx, |view, cx| {
                        view.calibration.message = format!(
                            "{} {}/{total} · {name}",
                            tr(lang, "正在补测", "Scoring"),
                            i + 1
                        );
                        cx.notify();
                    })
                    .is_err()
                {
                    return;
                }
                let result;
                (pixels, result) = cx
                    .background_executor()
                    .spawn(async move {
                        let result = onnx_ai::run_onnx_ai_inference(&pixels, preset, None, options);
                        (pixels, result)
                    })
                    .await;
                match result {
                    Ok(out) if (0.0..=1.0).contains(&out.ai_probability) => {
                        scores.insert(profile(&out.model_id, options), out.ai_probability);
                    }
                    _ => failures.push(name),
                }
            }
            let _ = this.update(cx, |view, cx| {
                let panel = &mut view.calibration;
                panel.job = None;
                panel.commit(lang, |book| book.record(&digest, label, scores));
                if !failures.is_empty() {
                    panel.message.push_str(&format!(
                        " {} {}",
                        tr(lang, "未计入失败的模型", "Skipped failed models"),
                        failures.join(", ")
                    ));
                }
                cx.notify();
            });
        }));
        cx.notify();
    }

    pub(super) fn render_calibration(
        &mut self,
        report: &AuthenticityReport,
        lang: Lang,
        theme: &ThemeColors,
        _window: &Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let store = self.store.read(cx);
        let Some(tab) = store.active_tab() else {
            return div();
        };
        let options = store.prefs.ai_inference_options();
        let key = (
            tab.id,
            tab.content_revision,
            store.prefs.ai_neural_config_key(),
        );
        let current = tab
            .authenticity_cache
            .as_ref()
            .is_some_and(|c| c.neural_config_key == key.2 && c.neural_error.is_none());
        let pending = tab
            .authenticity_cache
            .as_ref()
            .is_some_and(|c| c.neural_running || c.ensemble_running)
            || store.prefs.ai_model_download_state.is_downloading();
        if self.calibration.source.as_ref() != Some(&key) {
            self.init_feedback(key, lang, cx);
        }
        if !self.calibration.digest.is_empty() && self.calibration.evaluations.is_empty() {
            self.calibration.refresh(options);
        }
        let panel = &self.calibration;
        let mut body = div()
            .flex()
            .flex_col()
            .w_full()
            .gap(px(12.))
            .text_xs()
            .text_color(theme.text_primary);
        if let Some(error) = panel.fault.as_ref() {
            return body
                .child(div().text_color(theme.danger).child(error.clone()))
                .child(
                    compact_button_with_icon(
                        "retry-labels",
                        IconName::RefreshCw,
                        tr(lang, "重新读取", "Reload"),
                        ButtonVariant::Secondary,
                        false,
                        theme,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.leave_calibration();
                        cx.notify();
                    })),
                );
        }
        if panel.digest.is_empty() {
            return body.child(tr(lang, "正在核对图片指纹…", "Checking image fingerprint…"));
        }
        let saved = panel.book.samples.get(&panel.digest);
        let count = panel.book.samples.len();
        let status = saved.map_or_else(
            || tr(lang, "未标注", "Unlabeled"),
            |s| label_name(s.label, lang),
        );
        let info = div()
            .text_color(theme.text_secondary)
            .child(format!("#{} · {status}", &panel.digest[..10]));
        let guidance = tr(lang,
            "只标注来源确定的图片。截图需确认不含 AI 内容，编辑或混合图只留记录。相同像素只计一次。",
            "Label verified sources only. Screenshots should contain no AI content. Mixed images are excluded. Duplicate pixels count once.");
        let mut capture = section_card(theme)
            .child(section_heading(
                IconName::CheckCircle,
                theme.accent,
                tr(
                    lang,
                    "这张图的实际来源是什么？",
                    "What is the known source of this image?",
                ),
                Some(info),
                theme,
            ))
            .child(div().text_color(theme.text_secondary).child(guidance));
        let mut controls = div().flex().flex_wrap().items_center().gap(px(8.));
        let can_score =
            onnx_ai::is_runtime_installed() && !onnx_ai::cached_runnable_presets(None).is_empty();
        let mut choices = segmented_pill_container(theme);
        for (i, label) in CHOICES.iter().copied().enumerate() {
            let chip = segmented_pill_item(
                ("feedback-label", i),
                label_name(label, lang),
                panel.choice == Some(label),
                theme,
            );
            choices = choices.child(if panel.job.is_none() {
                chip.on_click(cx.listener(move |this, _, _, cx| {
                    this.calibration.choice = Some(label);
                    this.calibration.message.clear();
                    this.calibration.confirm_delete = None;
                    cx.notify();
                }))
            } else {
                chip
            });
        }
        controls = controls.child(choices);
        if panel.job.is_some() {
            controls = controls.child(
                compact_button_with_icon(
                    "stop-feedback",
                    IconName::X,
                    tr(lang, "停止并放弃本次标注", "Cancel without saving"),
                    ButtonVariant::Secondary,
                    false,
                    theme,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.calibration.job = None;
                    this.calibration.message =
                        tr(lang, "已停止，本次未保存。", "Cancelled. No changes saved.").into();
                    cx.notify();
                })),
            );
        } else if pending {
            controls = controls.child(tr(
                lang,
                "请等待当前检测完成",
                "Wait for detection to finish",
            ));
        } else if panel.choice.is_some() {
            let caption = if panel.choice == Some(Label::Edited) || !can_score {
                tr(lang, "保存标注", "Save label")
            } else {
                tr(
                    lang,
                    "保存并补测缺少的模型",
                    "Save and score missing models",
                )
            };
            controls = controls.child(
                compact_button_with_icon(
                    "save-feedback",
                    IconName::Check,
                    caption,
                    ButtonVariant::Primary,
                    false,
                    theme,
                )
                .on_click(cx.listener(move |this, _, _, cx| this.save_feedback(lang, cx))),
            );
        }
        capture = capture.child(controls);
        if !pending && !can_score {
            capture = capture.child(div().text_color(theme.text_secondary).child(tr(
                lang,
                "可先保存标注。安装推理运行库和内置模型后，重新打开这张图并保存即可补测。",
                "You can save the label now. Once the runtime and a built-in model are installed, reopen the image and save again to score it.",
            )));
        }
        if !panel.message.is_empty() {
            capture = capture.child(div().text_color(theme.accent).child(panel.message.clone()));
        }
        let available = if current {
            report_scores(report, options)
        } else {
            Scores::new()
        };
        body = body
            .child(capture)
            .child(self.render_model_rates(&available, options, lang, theme, cx));
        let prefix = match lang {
            Lang::Zh => format!("本地样本 · {count} 张"),
            Lang::En => format!("Local samples · {count}"),
        };
        let privacy = tr(lang,
            "本机只保存像素指纹、标签和模型分数，不保存图片、文件名或路径。可点击标签纠错，变更样本后需重新启用相关阈值。",
            "Only fingerprints, labels and scores stay on device. No images or paths. Click to correct labels. Changes disable affected thresholds.");
        let mut history = section_card(theme)
            .child(section_heading(
                IconName::FileText,
                theme.accent,
                prefix,
                None,
                theme,
            ))
            .child(div().text_color(theme.text_secondary).child(privacy));
        if count > 0 && panel.job.is_none() {
            history = history.child(self.render_feedback_history(lang, theme, cx));
        }
        body.child(history)
    }

    fn render_model_rates(
        &self,
        current: &Scores,
        options: InferenceOptions,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let panel = &self.calibration;
        let kind = if options.tta {
            tr(lang, "多裁切", "Multi-crop")
        } else {
            tr(lang, "单视图", "Single view")
        };
        let badge = pill_badge(
            format!("{} · {kind}", options.backend.label()),
            theme.slate_badge_bg,
            theme.slate_badge_fg,
        );
        let instruction = tr(lang,
            "每个模型至少需要 5 张 AI 图和 5 张非 AI 图。按类别留出约两成样本验证，误报和漏检均未增加才可启用。箭头预览新阈值在全部标注样本上的结果。",
            "Each model needs 5 AI and 5 non-AI images. About 20% per class are reserved to check for increased false alarms or misses. Arrows preview the new cutoff on all samples.");
        let mut card = section_card(theme)
            .child(section_heading(
                IconName::Activity,
                theme.accent,
                tr(
                    lang,
                    "本地高分筛查 · 参考线 75 分",
                    "Local screening · 75-point reference",
                ),
                Some(badge),
                theme,
            ))
            .child(
                div()
                    .text_color(theme.text_secondary)
                    .line_height(px(17.))
                    .child(instruction),
            );
        let line = || {
            div()
                .flex()
                .items_center()
                .w_full()
                .min_w_0()
                .gap(px(6.))
                .text_size(px(11.5))
        };
        card = card.child(
            line()
                .text_color(theme.text_secondary)
                .child(stat_cell(tr(lang, "内置模型", "Model")))
                .child(stat_cell(tr(lang, "本图分数", "This image")))
                .child(stat_cell(tr(lang, "实拍误报率", "Photo FPR")))
                .child(stat_cell(tr(lang, "截图误报率", "Screen FPR")))
                .child(stat_cell(tr(lang, "AI 检出率", "AI recall")))
                .child(stat_cell(tr(lang, "阈值 / 验证数", "Cut / held out")))
                .child(stat_cell(tr(lang, "辅助筛查", "Screening"))),
        );
        for (i, preset) in onnx_ai::BUILTIN_PRESETS.iter().copied().enumerate() {
            let key = profile(onnx_ai::preset_meta(preset).id, options);
            let Some(eval) = panel.evaluations.get(&key) else {
                continue;
            };
            let before = eval.baseline;
            let after = eval.preview;
            let enabled = panel.book.enabled.contains_key(&key);
            let value = current
                .get(&key)
                .or_else(|| panel.book.samples.get(&panel.digest)?.scores.get(&key));
            let score = value.map_or_else(|| "—".into(), |v| format!("{:.1}", v * 100.));
            let threshold = if eval.cutoff == REFERENCE {
                format!("{REFERENCE} / {}", eval.held_out)
            } else {
                format!("{REFERENCE} → {} / {}", eval.cutoff, eval.held_out)
            };
            let mut row = line()
                .min_h(px(26.))
                .border_t_1()
                .border_color(theme.border_subtle)
                .pt(px(4.))
                .child(stat_cell(onnx_preset_chip_labels(preset, lang).0).font(ui_font_medium()))
                .child(stat_cell(score))
                .child(rate_cell(before.photo, after.photo, theme))
                .child(rate_cell(before.screenshot, after.screenshot, theme))
                .child(rate_cell(before.generated, after.generated, theme))
                .child(stat_cell(threshold));
            row = if (enabled || eval.validated) && panel.job.is_none() {
                let (caption, icon) = if enabled {
                    (tr(lang, "撤销", "Disable"), IconName::Undo)
                } else {
                    (tr(lang, "启用", "Enable"), IconName::Check)
                };
                let cutoff = eval.cutoff;
                row.child(
                    div().flex_1().child(
                        compact_button_with_icon(
                            ("feedback-threshold", i),
                            icon,
                            caption,
                            ButtonVariant::SoftAccent,
                            enabled,
                            theme,
                        )
                        .h(px(24.))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.calibration.commit(lang, |book| {
                                if enabled {
                                    book.enabled.remove(&key);
                                } else {
                                    book.enabled.insert(key.clone(), cutoff);
                                }
                            });
                            cx.notify();
                        })),
                    ),
                )
            } else {
                let text = if enabled {
                    tr(lang, "已启用", "Active")
                } else if before.len() == 0 {
                    tr(lang, "尚无样本", "No data")
                } else if eval.held_out == 0 {
                    tr(lang, "样本不足", "Need data")
                } else if eval.cutoff == REFERENCE {
                    tr(lang, "保留参考线", "Keep 75")
                } else if !eval.validated {
                    tr(lang, "验证未通过", "Not validated")
                } else {
                    tr(lang, "请稍候", "Please wait")
                };
                row.child(stat_cell(text).text_color(theme.text_secondary))
            };
            card = card.child(row);
        }
        let caveat = tr(lang,
            "结果只代表所选样本，按后端选项和裁切设置分组。人脸模型和三分类也会响应换脸。阈值只影响解释页的单模型提示，不改变取证结论。",
            "Rates cover your samples, backend and crop mode. Face and 3-class models can flag swaps. Cutoffs affect model hints only. Forensic verdicts stay unchanged.");
        card.child(
            div()
                .line_height(px(17.))
                .text_color(theme.text_secondary)
                .child(caveat),
        )
    }

    fn render_feedback_history(
        &self,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let panel = &self.calibration;
        let pages = panel.book.samples.len().div_ceil(PAGE_SIZE);
        let page = panel.page.min(pages.saturating_sub(1));
        let mut list = div().flex().flex_col().gap(px(6.)).w_full();
        // Put the current fingerprint first so corrections do not depend on sorting.
        let ordered = panel
            .book
            .samples
            .iter()
            .filter(|(d, _)| **d == panel.digest)
            .chain(
                panel
                    .book
                    .samples
                    .iter()
                    .filter(|(d, _)| **d != panel.digest),
            );
        for (idx, (digest, sample)) in ordered.skip(page * PAGE_SIZE).take(PAGE_SIZE).enumerate() {
            let mut controls = segmented_pill_container(theme);
            for (j, label) in CHOICES.iter().copied().enumerate() {
                let id = digest.clone();
                controls = controls.child(
                    segmented_pill_item(
                        ("relabel", idx * 4 + j),
                        label_name(label, lang),
                        sample.label == label,
                        theme,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.calibration
                            .commit(lang, |book| book.record(&id, label, Scores::new()));
                        cx.notify();
                    })),
                );
            }
            let id = digest.clone();
            let armed = panel.confirm_delete.as_ref() == Some(digest);
            let button = compact_button_with_icon(
                ("forget-sample", idx),
                IconName::Trash,
                if armed {
                    tr(lang, "确认移除", "Confirm removal")
                } else {
                    tr(lang, "移除", "Remove")
                },
                if armed {
                    ButtonVariant::Danger
                } else {
                    ButtonVariant::Secondary
                },
                false,
                theme,
            )
            .on_click(cx.listener(move |this, _, _, cx| {
                if armed {
                    this.calibration.commit(lang, |book| book.forget(&id));
                } else {
                    this.calibration.confirm_delete = Some(id.clone());
                }
                cx.notify();
            }));
            let color = if digest == &panel.digest {
                theme.accent
            } else {
                theme.text_secondary
            };
            let mut row = div()
                .flex()
                .items_center()
                .flex_wrap()
                .gap(px(8.))
                .w_full()
                .child(
                    div()
                        .font(mono_font())
                        .text_color(color)
                        .child(format!("#{}", &digest[..10])),
                )
                .child(controls)
                .child(button);
            if armed {
                row = row.child(
                    compact_button_with_icon(
                        "cancel-forget",
                        IconName::X,
                        tr(lang, "取消", "Cancel"),
                        ButtonVariant::Ghost,
                        false,
                        theme,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.calibration.confirm_delete = None;
                        cx.notify();
                    })),
                );
            }
            list = list.child(row);
        }
        if pages > 1 {
            let mut nav = div()
                .flex()
                .items_center()
                .gap(px(8.))
                .child(format!("{} / {pages}", page + 1));
            for (id, dest, icon, label) in [
                (
                    "prev-feedback",
                    page.saturating_sub(1),
                    IconName::ChevronLeft,
                    tr(lang, "上一页", "Previous"),
                ),
                (
                    "next-feedback",
                    (page + 1).min(pages - 1),
                    IconName::ChevronRight,
                    tr(lang, "下一页", "Next"),
                ),
            ] {
                if dest != page {
                    nav = nav.child(
                        compact_button_with_icon(
                            id,
                            icon,
                            label,
                            ButtonVariant::Secondary,
                            false,
                            theme,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.calibration.page = dest;
                            this.calibration.confirm_delete = None;
                            cx.notify();
                        })),
                    );
                }
            }
            list = list.child(nav);
        }
        list
    }
}
