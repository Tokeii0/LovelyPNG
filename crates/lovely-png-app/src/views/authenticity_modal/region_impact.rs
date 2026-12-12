//! Inspect the sensitivity of a single classifier without modifying the report.
use super::*;
use crate::onnx_ai::{self, AiModelPreset, RegionImpact};
use crate::views::expert_mode::onnx_preset_chip_labels;
use gpui::{img, ObjectFit, Task};
use std::collections::HashMap;

// One point on the 0–100 scale is a display threshold only, never a verdict.
const SHOW_CHANGE: f32 = 1.0;

#[derive(Default)]
pub(super) struct ImpactPanel {
    source: Option<(u64, u64, String)>,
    model: Option<AiModelPreset>,
    preview: Option<Arc<RenderImage>>,
    blurred: Vec<Arc<RenderImage>>,
    results: HashMap<AiModelPreset, RegionImpact>,
    selected: Option<usize>,
    original: bool,
    job: Option<Task<()>>,
    progress: Option<(usize, usize)>,
    error: Option<String>,
}

enum Update {
    Preview(RgbaImageBuffer),
    Progress(usize, usize),
    Finished(Result<RegionImpact, String>),
}

fn change(map: &RegionImpact, i: usize) -> f32 {
    // Positive means that blurring the patch lowered the full image score.
    // Compute the visible delta from the two displayed, rounded scores.
    ((score_points(map.baseline) - score_points(map.cells[i].score)) * 10.).round() / 10.
}

fn score_points(score: f32) -> f32 {
    (score * 1000.).round() / 10.
}

fn top_drops(map: &RegionImpact) -> Vec<usize> {
    let mut order = (0..map.cells.len())
        .filter(|&i| change(map, i) >= SHOW_CHANGE)
        .collect::<Vec<_>>();
    order.sort_by(|&a, &b| change(map, b).total_cmp(&change(map, a)));
    order.truncate(3);
    order
}

pub(super) fn cell_name(i: usize, cols: usize) -> String {
    format!("{}{}", char::from(b'A' + (i % cols) as u8), i / cols + 1)
}

pub(super) fn fit(width: u32, height: u32, max_w: f32, max_h: f32) -> (f32, f32) {
    let k = (max_w / width as f32).min(max_h / height as f32);
    ((width as f32 * k).max(1.0), (height as f32 * k).max(1.0))
}

pub(super) fn point_label(delta: f32, lang: Lang) -> String {
    let n = delta.abs();
    if n < 0.05 {
        return tr(lang, "基本不变", "Unchanged").into();
    }
    match (lang, delta.is_sign_positive()) {
        (Lang::Zh, true) => format!("下降 {n:.1} 分"),
        (Lang::Zh, false) => format!("上升 {n:.1} 分"),
        (Lang::En, true) => format!("Down {n:.1} pts"),
        (Lang::En, false) => format!("Up {n:.1} pts"),
    }
}

impl ImpactPanel {
    fn select(&mut self, model: AiModelPreset) {
        // Dropping the receiver task disconnects the old worker at its next
        // progress call. It can no longer publish to this view.
        self.job = None;
        self.progress = None;
        self.error = None;
        self.model = Some(model);
        self.original = false;
        self.selected = self
            .results
            .get(&model)
            .and_then(|m| top_drops(m).first().copied());
    }

    fn focus(&mut self, i: usize) {
        self.original = false;
        self.selected = Some(i);
    }
}

impl AuthenticityModalView {
    pub(super) fn leave_impact_view(&mut self) {
        if let Some(preview) = self.impact.preview.take() {
            self.stale_images.push(preview);
        }
        self.stale_images.append(&mut self.impact.blurred);
        self.impact = ImpactPanel::default();
    }

    fn choose_impact_model(&mut self, model: AiModelPreset, cx: &mut Context<Self>) {
        self.impact.select(model);
        if self.impact.results.contains_key(&model) {
            return;
        }
        let store = self.store.read(cx);
        let Some(tab) = store.active_tab() else {
            return;
        };
        let pixels = tab
            .mod_decode
            .as_ref()
            .map(|d| d.image.clone())
            .or_else(|| {
                tab.is_png()
                    .then(|| {
                        decode_document(&tab.doc, &tab.preview_options)
                            .ok()
                            .map(|d| d.image)
                    })
                    .flatten()
            });
        let Some(pixels) = pixels else {
            self.impact.error = Some(
                tr(
                    store.prefs.lang,
                    "无法解码当前图片",
                    "Cannot decode this image",
                )
                .into(),
            );
            return;
        };
        let path = store.prefs.ai_custom_model_path.clone();
        let options = store.prefs.ai_inference_options();
        let need_preview = self.impact.preview.is_none();
        // At most 16 progress events, a thumbnail and the final scores.
        let (tx, rx) = async_channel::unbounded();
        cx.background_executor()
            .spawn(async move {
                if need_preview
                    && tx
                        .try_send(Update::Preview(make_preview_thumbnail(&pixels, 1200)))
                        .is_err()
                {
                    return;
                }
                if tx.is_closed() {
                    return;
                }
                let result = onnx_ai::run_region_impact(
                    &pixels,
                    model,
                    path.as_deref(),
                    options,
                    |done, total| tx.try_send(Update::Progress(done, total)).is_ok(),
                );
                let _ = tx.try_send(Update::Finished(result));
            })
            .detach();
        self.impact.job = Some(cx.spawn(async move |this, cx| {
            while let Ok(update) = rx.recv().await {
                if this
                    .update(cx, |view, cx| {
                        let panel = &mut view.impact;
                        match update {
                            Update::Preview(pixels) => {
                                panel.preview = Some(rgba_to_render_image(&pixels))
                            }
                            Update::Progress(done, total) => panel.progress = Some((done, total)),
                            Update::Finished(Ok(result)) => {
                                if panel.blurred.is_empty() {
                                    panel.blurred = result
                                        .cells
                                        .iter()
                                        .map(|cell| rgba_to_render_image(&cell.blurred))
                                        .collect();
                                }
                                panel.selected = top_drops(&result).first().copied();
                                panel.results.insert(model, result);
                            }
                            Update::Finished(Err(e)) => panel.error = Some(e),
                        }
                        cx.notify();
                    })
                    .is_err()
                {
                    break;
                }
            }
        }));
    }

    pub(super) fn render_region_impact(
        &mut self,
        lang: Lang,
        theme: &ThemeColors,
        window: &Window,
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
        let available =
            onnx_ai::cached_runnable_presets(store.prefs.ai_custom_model_path.as_deref());
        let preset = store.prefs.ai_model_preset;
        if !onnx_ai::is_runtime_installed() || available.is_empty() {
            self.leave_impact_view();
            return div()
                .flex()
                .flex_col()
                .items_center()
                .py(px(60.))
                .gap(px(12.))
                .child(icon(IconName::Cpu, 24., theme.text_muted))
                .child(tr(
                    lang,
                    "请先在「真伪取证 → AI 模型」下载运行库和一个模型。",
                    "Download the runtime and a model under Forensics → AI first.",
                ))
                .child(
                    compact_button_with_icon(
                        "impact-exit",
                        IconName::ChevronLeft,
                        tr(lang, "返回图片", "Back to image"),
                        ButtonVariant::Secondary,
                        false,
                        theme,
                    )
                    .on_click(cx.listener(|this, _, _, cx| this.close_modal(cx))),
                );
        }
        if self.impact.source.as_ref() != Some(&key) {
            self.leave_impact_view();
            self.impact.source = Some(key);
        }
        if self.impact.model.is_none_or(|m| !available.contains(&m)) {
            let model = if available.contains(&preset) {
                preset
            } else {
                available[0]
            };
            self.choose_impact_model(model, cx);
        }
        let panel = &self.impact;
        let model = panel.model.unwrap_or(preset);
        let result = panel.results.get(&model);
        let mut switcher = div().flex().items_center().flex_wrap().gap(px(5.)).child(
            div()
                .text_xs()
                .text_color(theme.text_secondary)
                .mr(px(3.))
                .child(tr(lang, "查看模型", "Model")),
        );
        for (i, choice) in available.into_iter().enumerate() {
            let chip = segmented_pill_item(
                ("impact-model", i),
                onnx_preset_chip_labels(choice, lang).0,
                choice == model,
                theme,
            )
            .bg(if choice == model {
                theme.accent_soft
            } else {
                theme.subcard_bg
            })
            .px(px(9.));
            switcher = switcher.child(if choice == model {
                chip
            } else {
                chip.on_click(cx.listener(move |this, _, _, cx| {
                    this.choose_impact_model(choice, cx);
                    cx.notify();
                }))
            });
        }
        let viewport_w = f32::from(window.viewport_size().width);
        let body_w = MODAL_WIDTH.min(viewport_w - 32.) - 42.;
        let stack = body_w < 695.;
        let stage_width = if stack { body_w } else { body_w - 317. };
        let stage_height =
            (clamp_modal_height(f32::from(window.viewport_size().height)) - 335.).clamp(280., 365.);
        let mut content = div()
            .flex()
            .w_full()
            .gap(px(14.))
            .when(stack, |el| el.flex_col());
        let mut stage = div()
            .flex()
            .flex_col()
            .gap(px(9.))
            .w(px(stage_width))
            .min_w_0();
        let mut head = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(7.))
            .h(px(29.))
            .child(
                div()
                    .truncate()
                    .min_w_0()
                    .font(ui_font_medium())
                    .text_xs()
                    .text_color(theme.text_secondary)
                    .child(
                        result
                            .map(|r| r.model_name.clone())
                            .unwrap_or_else(|| onnx_ai::preset_meta(model).name.to_owned()),
                    ),
            );
        if result.is_some() {
            head = head.child(
                compact_button_with_icon(
                    "impact-compare",
                    if panel.original {
                        IconName::Layers
                    } else {
                        IconName::Eye
                    },
                    if panel.original {
                        tr(lang, "显示影响图", "Show map")
                    } else {
                        tr(lang, "查看原图", "Original")
                    },
                    ButtonVariant::Secondary,
                    false,
                    theme,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.impact.original = !this.impact.original;
                    cx.notify();
                })),
            );
        }
        let mut board = div()
            .w_full()
            .h(px(stage_height))
            .rounded(px(10.))
            .flex()
            .items_center()
            .justify_center()
            .overflow_hidden()
            .bg(theme.stage_bg);
        if let Some(source) = panel.preview.as_ref() {
            let (w, h) = result.map(|m| (m.width, m.height)).unwrap_or_else(|| {
                let sz = source.size(0);
                (sz.width.into(), sz.height.into())
            });
            let size = fit(w, h, stage_width, stage_height);
            let mut plane = div()
                .relative()
                .w(px(size.0))
                .h(px(size.1))
                .flex_shrink_0()
                .child(img(source.clone()).size_full().object_fit(ObjectFit::Fill));
            if let Some(map) = result.filter(|_| !panel.original) {
                plane = self.render_impact_cells(plane, map, size, cx);
            }
            board = board.child(plane);
        }
        stage = stage.child(head).child(board);
        if result.is_some() {
            let key_item = |color, label: &'static str| {
                div()
                    .flex()
                    .items_center()
                    .gap(px(5.))
                    .child(div().size(px(9.)).rounded(px(3.)).bg(color))
                    .child(label)
            };
            stage = stage.child(
                div()
                    .flex()
                    .items_center()
                    .flex_wrap()
                    .gap(px(12.))
                    .text_size(px(11.))
                    .text_color(theme.text_secondary)
                    .child(tr(lang, "模糊后", "After blur"))
                    .child(key_item(warm(), tr(lang, "分数下降", "Score drops")))
                    .child(key_item(cool(), tr(lang, "分数上升", "Score rises")))
                    .child(key_item(
                        theme.text_muted,
                        tr(lang, "变化不足 1 分", "Under 1 pt"),
                    )),
            );
        }
        let detail = if let Some(map) = result {
            self.render_impact_details(map, lang, theme, cx)
        } else {
            self.render_impact_progress(model, lang, theme, cx)
        };
        content = content
            .child(stage)
            .child(div().flex_1().min_w_0().child(detail));
        div().flex().flex_col().gap(px(12.)).w_full().text_color(theme.text_primary)
            .child(div().flex().flex_col().gap(px(3.))
                .child(div().font(ui_font_semibold()).text_size(px(16.)).child(tr(lang,
                    "哪些区域影响了 AI 分数？","Which areas affect the AI score?")))
                .child(div().text_xs().text_color(theme.text_secondary).child(tr(lang,
                    "每次只模糊一格，再让同一模型看整张图。橙色表示模糊后分数降低，蓝色表示升高。点击格子对照细节。",
                    "We blur one area at a time and rescore the image. Orange shows a drop, blue a rise. Select a cell to compare details."))))
            .child(switcher).child(content)
            .child(div().flex().items_center().gap(px(6.)).text_xs().text_color(theme.text_secondary)
                .child(icon(IconName::Info,14.,theme.info)).child(tr(lang,
                    "这里只解释所选模型的分数。模糊本身也会影响结果，高亮不能证明该处由 AI 生成。原图和报告保持不变。",
                    "This view explains one model. Blur can affect scores. Highlights cannot prove AI generation. The image and report are unchanged.")))
    }

    fn render_impact_cells(
        &self,
        mut plane: Div,
        map: &RegionImpact,
        (w, h): (f32, f32),
        cx: &mut Context<Self>,
    ) -> Div {
        let white = hexa_hsla(0xffff_ffff);
        let sx = w / map.width as f32;
        let sy = h / map.height as f32;
        for (i, cell) in map.cells.iter().enumerate() {
            let delta = change(map, i);
            let active = self.impact.selected == Some(i);
            let colored = delta.abs() >= SHOW_CHANGE;
            let color = if delta > 0. { warm() } else { cool() };
            let opacity = if colored {
                0.14 + 0.44 * (delta.abs() / 20.).min(1.)
            } else {
                0.
            };
            let cw = cell.width as f32 * sx;
            let ch = cell.height as f32 * sy;
            let mut area = div()
                .id(("impact-cell", i))
                .absolute()
                .left(px(cell.x as f32 * sx))
                .top(px(cell.y as f32 * sy))
                .w(px(cw))
                .h(px(ch))
                .flex()
                .items_center()
                .justify_center()
                .overflow_hidden()
                .bg(color.opacity(opacity))
                .border_1()
                .border_color(white.opacity(0.26))
                .when(active, |el| el.border_2().border_color(white))
                .hover(move |s| s.border_color(white))
                .cursor_pointer()
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.impact.focus(i);
                    cx.notify();
                }));
            if (active || colored) && cw >= 28. && ch >= 22. {
                let mut label = cell_name(i, map.columns);
                if colored && cw >= 70. {
                    label.push_str(&format!(
                        " {}{:.1}",
                        if delta > 0. { "↓" } else { "↑" },
                        delta.abs()
                    ));
                }
                area = area.child(
                    div()
                        .px(px(5.))
                        .py(px(2.))
                        .rounded(px(5.))
                        .bg(if active {
                            white
                        } else {
                            hexa_hsla(0x0f17_2acc)
                        })
                        .text_color(if active {
                            hexa_hsla(0x0f17_2aff)
                        } else {
                            white
                        })
                        .font(ui_font_semibold())
                        .text_size(px(11.))
                        .whitespace_nowrap()
                        .child(label),
                );
            }
            plane = plane.child(area);
        }
        plane
    }

    fn render_impact_details(
        &self,
        map: &RegionImpact,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let drops = top_drops(map);
        let mut detail = div()
            .flex()
            .flex_col()
            .w_full()
            .min_w_0()
            .gap(px(10.))
            .pt(px(5.))
            .text_xs()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(div().font(ui_font_semibold()).text_sm().child(tr(
                        lang,
                        "全图 AI 分数",
                        "Full-image AI score",
                    )))
                    .child(pill_badge(
                        format!("{} × {}", map.columns, map.rows),
                        theme.slate_badge_bg,
                        theme.slate_badge_fg,
                    )),
            );
        let selected = self.impact.selected;
        let score = |label: &'static str, value: f32, blurred: bool| {
            div()
                .flex()
                .flex_col()
                .gap(px(3.))
                .flex_1()
                .child(div().text_color(theme.text_secondary).child(label))
                .when_some(selected, |el, i| {
                    let preview = if blurred {
                        self.impact.blurred.get(i).map(|image| {
                            div().w_full().h(px(62.)).child(
                                img(image.clone())
                                    .size_full()
                                    .object_fit(ObjectFit::Contain),
                            )
                        })
                    } else {
                        self.impact.preview.as_ref().map(|source| {
                            cell_thumbnail(source.clone(), map, &map.cells[i], 120., 62.)
                        })
                    };
                    el.when_some(preview, |el, image| {
                        el.child(
                            div()
                                .w_full()
                                .h(px(62.))
                                .flex()
                                .justify_center()
                                .items_center()
                                .bg(theme.stage_bg)
                                .rounded(px(5.))
                                .overflow_hidden()
                                .child(image),
                        )
                    })
                })
                .child(
                    div()
                        .font(ui_font_semibold())
                        .text_size(px(22.))
                        .child(format!("{:.1}", score_points(value))),
                )
        };
        let mut group = div()
            .flex()
            .flex_col()
            .gap(px(7.))
            .w_full()
            .p(px(11.))
            .rounded(px(10.))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(theme.border_subtle);
        let mut scores = div().flex().items_center().gap(px(12.)).child(score(
            tr(lang, "原图", "Original"),
            map.baseline,
            false,
        ));
        if let Some(i) = selected {
            let diff = change(map, i);
            let name = cell_name(i, map.columns);
            let (color, bg, explanation) = if diff >= SHOW_CHANGE {
                (theme.warning,theme.warning_soft,tr(lang,
                    "模糊后分数降低，模型可能依赖这里的细节。可对照检查文字、边缘或纹理。",
                    "The score fell after blurring. Check the text, edges and textures in this area."))
            } else if diff <= -SHOW_CHANGE {
                (theme.info,theme.info_soft,tr(lang,
                    "模糊这格后分数升高。原有细节可能让模型给出更低的 AI 分数。",
                    "The score rose after blurring. The original detail may have lowered the AI score."))
            } else {
                (theme.text_secondary,theme.slate_badge_bg,tr(lang,
                    "变化不足 1 分，这次测试没有显示这格有明显影响。",
                    "The score moved by less than one point. This test shows little effect here."))
            };
            scores = scores
                .child(icon(IconName::ChevronRight, 17., theme.text_muted))
                .child(score(
                    tr(lang, "模糊选区后", "After blur"),
                    map.cells[i].score,
                    true,
                ));
            group = group
                .child(scores)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(8.))
                        .child(div().font(ui_font_semibold()).child(match lang {
                            Lang::Zh => format!("区域 {name}"),
                            Lang::En => format!("Cell {name}"),
                        }))
                        .child(pill_badge(point_label(diff, lang), bg, color)),
                )
                .child(
                    div()
                        .text_color(theme.text_secondary)
                        .line_height(px(18.))
                        .child(explanation),
                );
        } else {
            group = group.child(scores).child(
                div()
                    .text_color(theme.text_secondary)
                    .line_height(px(18.))
                    .child(tr(
                        lang,
                        "点击图中任意一格，查看模糊该区域后的全图分数。",
                        "Select any cell to see the full-image score after blurring that area.",
                    )),
            );
        }
        detail = detail.child(group);
        if drops.is_empty() {
            return detail
                .child(div().font(ui_font_semibold()).child(tr(
                    lang,
                    "没有单个区域让分数明显下降",
                    "No single area caused a clear drop",
                )))
                .child(
                    div()
                        .line_height(px(18.))
                        .text_color(theme.text_secondary)
                        .child(tr(
                            lang,
                            "可能是多处细节共同影响了模型，也可能是模型对模糊不敏感。",
                            "Details may matter together, or the model may be insensitive to blur.",
                        )),
                );
        }
        detail = detail.child(div().font(ui_font_semibold()).child(tr(
            lang,
            "模糊后降分最多的区域",
            "Largest drops after blurring",
        )));
        let mut list = div().flex().flex_col().gap(px(5.));
        for i in drops {
            let active = selected == Some(i) && !self.impact.original;
            let hover = theme.accent_border;
            let row = div()
                .id(("impact-rank", i))
                .flex()
                .items_center()
                .gap(px(10.))
                .py(px(5.))
                .px(px(8.))
                .rounded(px(8.))
                .border_1()
                .border_color(if active {
                    theme.accent_border
                } else {
                    theme.border_subtle
                })
                .bg(if active {
                    theme.accent_soft
                } else {
                    theme.card_bg
                })
                .cursor_pointer()
                .hover(move |s| s.border_color(hover))
                .when_some(self.impact.preview.clone(), |el, image| {
                    el.child(cell_thumbnail(image, map, &map.cells[i], 46., 26.))
                })
                .child(
                    div()
                        .font(ui_font_semibold())
                        .flex_1()
                        .child(cell_name(i, map.columns)),
                )
                .child(
                    div()
                        .font(ui_font_medium())
                        .text_color(theme.warning)
                        .child(point_label(change(map, i), lang)),
                )
                .child(icon(IconName::ChevronRight, 13., theme.text_muted))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.impact.focus(i);
                    cx.notify();
                }));
            list = list.child(row);
        }
        detail.child(list)
    }

    fn render_impact_progress(
        &self,
        model: AiModelPreset,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let mut body = div()
            .flex()
            .flex_col()
            .w_full()
            .gap(px(12.))
            .pt(px(44.))
            .text_xs()
            .text_color(theme.text_secondary);
        if self.impact.error.is_some() || self.impact.job.is_none() {
            if let Some(error) = self.impact.error.as_ref() {
                body = body
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_color(theme.danger)
                            .child(tr(
                                lang,
                                "未完成分析，请重试或切换模型",
                                "Analysis failed. Retry or switch models.",
                            )),
                    )
                    .child(
                        div()
                            .line_height(px(18.))
                            .child(truncate_display_label(error, 180)),
                    );
            } else {
                body = body.child(tr(lang, "已停止区域分析", "Analysis stopped"));
            }
            return body.child(
                compact_button_with_icon(
                    "impact-retry",
                    IconName::RefreshCw,
                    tr(lang, "重新分析", "Try again"),
                    ButtonVariant::SoftAccent,
                    false,
                    theme,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.choose_impact_model(model, cx);
                    cx.notify();
                })),
            );
        }
        let (label, frac) = match self.impact.progress {
            Some((done, total)) => {
                let n = done + 1;
                let label = match lang {
                    Lang::Zh => format!("正在分析第 {n} 格，共 {total} 格"),
                    Lang::En => format!("Checking area {n} of {total}"),
                };
                (label, (done + 1) as f32 / (total + 1) as f32)
            }
            None => (
                tr(lang, "正在计算原图分数…", "Scoring the original image…").to_owned(),
                0.,
            ),
        };
        body.child(div().font(ui_font_semibold()).text_color(theme.text_primary).text_sm().child(label))
            .child(div().w_full().h(px(6.)).rounded(px(3.)).bg(theme.track_bg)
                .child(div().h_full().rounded(px(3.)).w(relative(frac)).bg(theme.accent)))
            .child(div().line_height(px(18.)).child(tr(lang,
                "本机逐格复核需要多次推理。切换模型或离开页面会停止当前分析。",
                "Each area needs a separate local inference. Switching models or leaving this page stops the scan.")))
            .child(compact_button_with_icon("impact-stop",IconName::X,tr(lang,"停止分析","Stop analysis"),ButtonVariant::Secondary,false,theme)
                .on_click(cx.listener(|this,_,_,cx| {
                    this.impact.job = None;
                    cx.notify();
                })))
    }
}

fn warm() -> Hsla {
    hexa_hsla(0xff71_24ff)
}
fn cool() -> Hsla {
    hexa_hsla(0x1789_ffff)
}

// Crop using the same texture as the main preview, with no additional GPU images.
fn cell_thumbnail(
    source: Arc<RenderImage>,
    map: &RegionImpact,
    cell: &onnx_ai::ImpactCell,
    max_w: f32,
    max_h: f32,
) -> Div {
    let (w, h) = fit(cell.width, cell.height, max_w, max_h);
    let sx = w / cell.width as f32;
    let sy = h / cell.height as f32;
    div()
        .flex()
        .items_center()
        .justify_center()
        .w(px(max_w))
        .h(px(max_h))
        .child(
            div()
                .relative()
                .overflow_hidden()
                .w(px(w))
                .h(px(h))
                .rounded(px(4.))
                .child(
                    img(source)
                        .absolute()
                        .object_fit(ObjectFit::Fill)
                        .left(px(-(cell.x as f32) * sx))
                        .top(px(-(cell.y as f32) * sy))
                        .w(px(map.width as f32 * sx))
                        .h(px(map.height as f32 * sy)),
                ),
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mock_map(scores: &[f32]) -> RegionImpact {
        RegionImpact {
            model_name: "test".into(),
            baseline: 0.6214,
            width: 400,
            height: 100,
            columns: 4,
            rows: 1,
            cells: scores
                .iter()
                .enumerate()
                .map(|(i, &score)| onnx_ai::ImpactCell {
                    x: i as u32 * 100,
                    y: 0,
                    width: 100,
                    height: 100,
                    score,
                    blurred: RgbaImageBuffer::new_transparent(1, 1),
                })
                .collect(),
        }
    }

    #[test]
    fn only_rank_visible_decreases_and_match_the_displayed_precision() {
        let map = mock_map(&[0.6036, 0.99, 0.42, 0.611]);
        assert_eq!(change(&map, 0), 1.7);
        assert_eq!(top_drops(&map), [2, 0, 3]);
        assert_eq!(point_label(change(&map, 1), Lang::Zh), "上升 36.9 分");
        assert_eq!(point_label(change(&map, 0), Lang::En), "Down 1.7 pts");
        assert!(top_drops(&mock_map(&[0.62, 0.619, 0.99, 0.62])).is_empty());
    }

    #[test]
    fn switching_models_resets_selection_and_reuses_only_their_own_results() {
        let mut panel = ImpactPanel::default();
        let first = AiModelPreset::Frontier2026Fp16;
        panel
            .results
            .insert(first, mock_map(&[0.62, 0.2, 0.8, 0.55]));
        panel.select(first);
        assert_eq!(panel.selected, Some(1));
        panel.original = true;
        panel.focus(3);
        assert!(!panel.original);
        assert_eq!(panel.selected, Some(3));
        panel.select(AiModelPreset::DistilledInt8);
        assert_eq!(panel.selected, None);
        panel.select(first);
        assert_eq!(panel.selected, Some(1));
        assert_eq!(cell_name(11, 4), "D3");
        assert_eq!(fit(400, 100, 300., 300.), (300., 75.));
        assert_eq!(fit(100, 400, 300., 300.), (75., 300.));
    }
}
