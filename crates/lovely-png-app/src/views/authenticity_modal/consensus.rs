//! Position-aligned heatmap for blur sensitivity and two-scale local checks.
use super::review_job::ReviewJob;
use super::*;
use crate::onnx_ai::{
    self,
    review::{self, Agreement, ModelMap},
    AiModelPreset,
};
use crate::views::expert_mode::onnx_preset_chip_labels;
use gpui::{img, ObjectFit, Task};

struct Preview {
    image: Arc<RenderImage>,
    pixels: Arc<RgbaImageBuffer>,
}

#[derive(Default)]
pub(super) struct ConsensusPanel {
    key: Option<(u64, u64, u64, String)>,
    models: Vec<AiModelPreset>,
    job: ReviewJob<Vec<ModelMap>>,
    preview: Option<Preview>,
    preview_task: Option<Task<()>>,
    selected: Option<usize>,
    edits: bool,
    original: bool,
}

fn paint(value: Agreement) -> Hsla {
    hexa_hsla(match value {
        Agreement::Multiple => 0xf137_45ff,
        Agreement::Split => 0x2475_faff,
        Agreement::One => 0xf890_23ff,
        Agreement::None => 0x0000_0000,
    })
}

fn meaning(value: Agreement, lang: Lang) -> &'static str {
    match value {
        Agreement::Multiple => tr(lang, "多个模型", "Multiple"),
        Agreement::Split => tr(lang, "方向分歧", "Disagreement"),
        Agreement::One => tr(lang, "单个模型", "Single"),
        Agreement::None => tr(lang, "未达到提示条件", "No flag"),
    }
}

impl AuthenticityModalView {
    pub(super) fn leave_consensus(&mut self) {
        if let Some(preview) = self.consensus.preview.take() {
            self.stale_images.push(preview.image);
        }
        self.consensus = Default::default();
    }

    fn prepare_consensus_preview(&mut self, cx: &mut Context<Self>) {
        let Some(tab) = self.store.read(cx).active_tab() else {
            return;
        };
        // Snapshot only one source. The scan and its overlay share the same
        // pixels, even if the canvas completes a later decode in the meantime.
        let cached = tab.mod_decode.as_ref().map(|d| d.image.clone());
        let fallback = (cached.is_none() && tab.is_png())
            .then(|| (tab.doc.clone(), tab.preview_options.clone()));
        self.consensus.preview_task = Some(cx.spawn(async move |this, cx| {
            let preview = cx
                .background_executor()
                .spawn(async move {
                    let pixels = cached.or_else(|| {
                        let (doc, options) = fallback?;
                        decode_document(&doc, &options).ok().map(|d| d.image)
                    })?;
                    let thumb = make_preview_thumbnail(&pixels, 1200);
                    Some((Arc::new(pixels), thumb))
                })
                .await;
            let _ = this.update(cx, |view, cx| {
                let panel = &mut view.consensus;
                panel.preview = preview.map(|(pixels, thumb)| Preview {
                    image: rgba_to_render_image(&thumb),
                    pixels,
                });
                panel.preview_task = None;
                cx.notify();
            });
        }));
    }

    fn start_consensus(&mut self, cx: &mut Context<Self>) {
        let Some(preview) = &self.consensus.preview else {
            return;
        };
        let image = preview.pixels.clone();
        let store = self.store.read(cx);
        let opts = store.prefs.ai_inference_options();
        let lang = store.prefs.lang;
        let models = self.consensus.models.clone();
        if models.len() < 2 {
            return;
        }
        self.consensus.selected = None;
        self.consensus.original = false;
        self.consensus.job = ReviewJob::start(
            cx,
            |view| &mut view.consensus.job,
            move |progress| {
                let mut maps = Vec::new();
                for (k, &p) in models.iter().enumerate() {
                    let name = onnx_preset_chip_labels(p, lang).0;
                    if !progress(k * 18, models.len() * 18, name.to_string()) {
                        return Err("Cancelled".into());
                    }
                    let map = review::scan_model(&image, p, opts, |i, n| {
                        progress(k * n + i, models.len() * n, name.to_string())
                    })
                    .map_err(|e| format!("{name} · {e}"))?;
                    maps.push(map);
                }
                Ok(maps)
            },
        );
        cx.notify();
    }

    pub(super) fn render_consensus(
        &mut self,
        report: &AuthenticityReport,
        lang: Lang,
        theme: &ThemeColors,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let store = self.store.read(cx);
        let Some(tab) = store.active_tab() else {
            return div();
        };
        let available = review::available_models();
        let runtime = onnx_ai::is_runtime_installed();
        let large_enough = report.image_width.min(report.image_height) >= 128;
        let ready = runtime && available.len() >= 2 && large_enough;
        let key = ready.then(|| {
            (
                tab.id,
                tab.content_revision,
                tab.render_revision,
                store.prefs.ai_neural_config_key(),
            )
        });
        let mut body = div()
            .flex()
            .flex_col()
            .gap(px(10.))
            .w_full()
            .text_xs()
            .line_height(px(18.))
            .text_color(theme.text_secondary);
        if self.consensus.key != key || self.consensus.models.iter().any(|p| !available.contains(p))
        {
            self.leave_consensus();
            self.consensus.key = key;
            if ready {
                self.consensus.models = available.iter().take(2).copied().collect();
                self.prepare_consensus_preview(cx);
            }
        }
        let panel = &self.consensus;
        let edit = panel.edits;
        let mut tabs = segmented_pill_container(theme);
        for (flag, id, title) in [
            (
                false,
                "votes-impact",
                tr(lang, "多模型共识热图", "Agreement map"),
            ),
            (true, "votes-edit", tr(lang, "局部重绘复核", "Local edits")),
        ] {
            tabs = tabs.child(
                segmented_pill_item(id, title, edit == flag, theme).on_click(cx.listener(
                    move |this, _, _, cx| {
                        this.consensus.edits = flag;
                        this.consensus.original = false;
                        this.consensus.selected = None;
                        cx.notify();
                    },
                )),
            );
        }
        let mut options = div()
            .flex()
            .items_center()
            .flex_wrap()
            .gap(px(6.))
            .child(tabs);

        for (idx, p) in available.iter().copied().enumerate() {
            let active = panel.models.contains(&p);
            let chip = segmented_pill_item(
                ("vote-model", idx),
                onnx_preset_chip_labels(p, lang).0,
                active,
                theme,
            )
            .px(px(7.))
            .bg(if active {
                theme.accent_soft
            } else {
                theme.subcard_bg
            });
            options = options.child(if !ready || panel.job.running() {
                chip
            } else {
                chip.on_click(cx.listener(move |this, _, _, cx| {
                    let state = &mut this.consensus;
                    if active {
                        state.models.retain(|&m| m != p)
                    } else {
                        state.models.push(p)
                    }
                    state.job = Default::default();
                    state.selected = None;
                    cx.notify();
                }))
            });
        }
        if !large_enough {
            return body.child(options).child(tr(
                lang,
                "图片的宽和高都需要至少 128 像素，否则分格后区域过小。",
                "Use an image at least 128 pixels wide and tall so each cell has enough detail.",
            ));
        }
        if !runtime || available.len() < 2 {
            let hint = tr(
                lang,
                "请在「AI 模型」安装运行库和至少两个通用图片模型。推荐组合含 Frontier 和 CVPR25。",
                "Install the runtime and at least two image detectors under AI. The recommended bundle includes Frontier and CVPR25.",
            );
            return body.child(options).child(hint);
        }
        let Some(preview) = &panel.preview else {
            let message = if panel.preview_task.is_some() {
                tr(lang, "正在生成预览…", "Preparing preview…")
            } else {
                tr(
                    lang,
                    "图片无法解码，请检查原文件。",
                    "Cannot decode this image. Check the source file.",
                )
            };
            return body.child(options).child(message);
        };
        if panel.models.len() >= 2 && !panel.job.running() {
            options = options.child(
                compact_button_with_icon(
                    "vote-scan",
                    IconName::Scan,
                    tr(lang, "开始扫描", "Run both maps"),
                    ButtonVariant::Primary,
                    false,
                    theme,
                )
                .on_click(cx.listener(|this, _, _, cx| this.start_consensus(cx))),
            );
        }
        let instructions = if edit {
            tr(
                lang,
                "分别检测每格和扩大到 1.5 倍的范围。两次都只用单视图，部分模型可能只看区域中心。红色表示多个模型提示局部异常，无法据此确认重绘。",
                "Each cell and its 1.5× context use a single view. Some models see only the center. Red marks shared anomalies and cannot establish inpainting.",
            )
        } else {
            tr(
                lang,
                "在副本上逐格模糊，每次只改一格。红色表示至少两个模型降分，橙色表示仅一个模型降分，蓝色表示有升有降。变化不到 1 分不计。",
                "Blur one area at a time. Red means two or more scores dropped, orange means one, blue means opposing changes. Changes below one point are ignored.",
            )
        };
        body = body.child(options).child(instructions);
        let Some(maps) = panel.job.result.as_deref() else {
            body = body.child(
                panel
                    .job
                    .status(lang, theme, cx, |view| &mut view.consensus.job),
            );
            if !panel.job.running() {
                body=body.child(tr(lang,"选择至少两个模型后开始。一次扫描生成两种视图。人脸专用、旧扩散和未知用途的自定义模型不参与通用区域投票。",
                    "Choose at least two detectors. One scan builds both maps. Face-only, legacy diffusion and custom models are excluded."));
            }
            return body.child(
                img(preview.image.clone())
                    .object_fit(ObjectFit::Contain)
                    .w_full()
                    .h(px(310.)),
            );
        };
        let map = &maps[0].impact;
        let values = (0..map.cells.len())
            .map(|i| review::at_cell(maps, i, edit))
            .collect::<Vec<_>>();
        let count = values.iter().filter(|&&v| v == Agreement::Multiple).count();
        let selected = panel.selected.or_else(|| {
            [Agreement::Multiple, Agreement::Split, Agreement::One]
                .into_iter()
                .find_map(|v| values.iter().position(|&x| x == v))
        });
        let mut legend = div().flex().items_center().flex_wrap().gap(px(12.));
        for a in [Agreement::Multiple, Agreement::One, Agreement::Split] {
            legend = legend.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(5.))
                    .child(status_dot(paint(a)))
                    .child(meaning(a, lang)),
            );
        }
        body = body.child(
            legend.child(div().flex_1()).child(
                compact_button_with_icon(
                    "votes-original",
                    IconName::Eye,
                    if panel.original {
                        tr(lang, "显示热图", "Show map")
                    } else {
                        tr(lang, "查看原图", "Original")
                    },
                    ButtonVariant::Secondary,
                    false,
                    theme,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.consensus.original = !this.consensus.original;
                    cx.notify();
                })),
            ),
        );
        let screen = f32::from(window.viewport_size().width);
        let w = (screen.min(972.) - 74.).max(280.);
        let stack = w < 725.;
        let width = if stack { w } else { w - 365. };
        let height =
            (clamp_modal_height(f32::from(window.viewport_size().height)) - 305.).clamp(260., 390.);
        let (pw, ph) = super::region_impact::fit(map.width, map.height, width, height);
        let mut plane = div().relative().w(px(pw)).h(px(ph)).flex_shrink_0().child(
            img(preview.image.clone())
                .size_full()
                .object_fit(ObjectFit::Fill),
        );
        if !panel.original {
            let white = hexa_hsla(0xffffffff);
            for (i, c) in map.cells.iter().enumerate() {
                let x = pw / map.width as f32;
                let y = ph / map.height as f32;
                let v = values[i];
                let current = selected == Some(i);
                let mut tile = div()
                    .id(("votes-tile", i))
                    .absolute()
                    .overflow_hidden()
                    .left(px(c.x as f32 * x))
                    .top(px(c.y as f32 * y))
                    .w(px(c.width as f32 * x))
                    .h(px(c.height as f32 * y))
                    .flex()
                    .items_center()
                    .justify_center()
                    .border_1()
                    .border_color(white.opacity(0.3))
                    .hover(move |s| s.border_color(white))
                    .when(v != Agreement::None, |e| e.bg(paint(v).opacity(0.4)))
                    .when(current, |e| e.border_2().border_color(white))
                    .cursor_pointer()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.consensus.selected = Some(i);
                        cx.notify();
                    }));
                if (current || v != Agreement::None) && pw > 128. && ph > 100. {
                    tile = tile.child(pill_badge(
                        super::region_impact::cell_name(i, map.columns),
                        hexa_hsla(0x101724da),
                        white,
                    ));
                }
                plane = plane.child(tile);
            }
        }
        let board = div()
            .w(px(width))
            .h(px(height))
            .rounded(px(10.))
            .overflow_hidden()
            .bg(theme.stage_bg)
            .flex()
            .items_center()
            .justify_center()
            .child(plane);
        let mut detail = section_card(theme)
            .flex_1()
            .min_w_0()
            .child(section_heading(
                IconName::Layers,
                theme.accent,
                match lang {
                    Lang::Zh => format!("共同提示 {count} 格 · 点击图块查看"),
                    Lang::En => format!("{count} shared flags · Select a cell"),
                },
                None,
                theme,
            ));
        if let Some(i) = selected {
            let title = format!(
                "{}   ·   {}",
                super::region_impact::cell_name(i, map.columns),
                meaning(values[i], lang)
            );
            detail = detail.child(
                div()
                    .font(ui_font_semibold())
                    .text_color(theme.text_primary)
                    .child(title),
            );
            for m in maps {
                let drop = m.drop_at(i);
                let detail_line = if edit {
                    let scores = [m.local[i], m.expanded[i], m.background, m.impact.baseline]
                        .map(review::score_points);
                    let [a, b, c, d] = scores;
                    match lang {
                        Lang::Zh => {
                            format!("本格 {a:.1} · 扩大 {b:.1} · 中位 {c:.1} · 全图 {d:.1}")
                        }
                        Lang::En => {
                            format!("Cell {a:.1} · Context {b:.1} · Median {c:.1} · Full {d:.1}")
                        }
                    }
                } else {
                    format!(
                        "{:.1}   →   {:.1}    {}",
                        review::score_points(m.impact.baseline),
                        review::score_points(m.impact.cells[i].score),
                        super::region_impact::point_label(drop, lang)
                    )
                };
                detail = detail.child(
                    div()
                        .flex()
                        .flex_col()
                        .min_w_0()
                        .child(
                            div()
                                .truncate()
                                .font(ui_font_medium())
                                .text_color(theme.text_primary)
                                .child(m.impact.model_name.clone()),
                        )
                        .child(detail_line),
                );
            }
        } else {
            detail = detail.child(tr(
                lang,
                "没有符合条件的区域。可以点击任意一格查看原始分数。",
                "No area met the criteria. Select any cell for its scores.",
            ));
        }
        if edit {
            let thresholds = tr(
                lang,
                "每个模型需同时满足本格 ≥80、扩大 ≥65、所有格中位数 ≤35、全图 <65。若另一模型本格 ≤25 且扩大 ≤35，显示分歧。",
                "A vote needs cell ≥80, context ≥65, median of all cells ≤35 and full image <65. A cell ≤25 and context ≤35 on another model indicate disagreement.",
            );
            detail = detail.child(thresholds);
        }
        body.child(div().flex().w_full().gap(px(14.)).when(stack,|e|e.flex_col()).child(board).child(detail))
            .child(tr(lang,"本页是独立复核。截图文字、压缩和裁切边缘也可能引起分差，区域提示不会改写原有结论。",
                "Text, compression and crop edges can affect scores. These checks do not change the report."))
    }
}
