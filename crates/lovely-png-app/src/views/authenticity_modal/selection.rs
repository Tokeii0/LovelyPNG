//! Non-destructive screenshot extraction and manual ROI comparison.
use super::*;
use crate::onnx_ai::{self, AiModelPreset, OnnxInferenceOutput};
use crate::views::expert_mode::onnx_preset_chip_labels;
use gpui::{
    canvas, img, Bounds, MouseDownEvent, MouseMoveEvent, MouseUpEvent, ObjectFit, Pixels, Point,
    Task,
};
use lovely_png_core::AiEvidenceKind;
use std::{cell::Cell, collections::HashMap, rc::Rc};

mod layout;

type Pos = (u32, u32);

/// Half-open original pixel coordinates, independent of preview zoom and DPI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rect {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
}

impl Rect {
    fn between(a: Pos, b: Pos) -> Self {
        Self {
            x0: a.0.min(b.0),
            x1: a.0.max(b.0),
            y0: a.1.min(b.1),
            y1: a.1.max(b.1),
        }
    }
    fn width(self) -> u32 {
        self.x1 - self.x0
    }
    fn height(self) -> u32 {
        self.y1 - self.y0
    }
    fn dimensions(self) -> String {
        format!("{} × {} px", self.width(), self.height())
    }
    fn scaled(self, from: Pos, to: Pos) -> Self {
        let scale = |v: u32, a: u32, b: u32| {
            ((u64::from(v) * u64::from(b) + u64::from(a / 2)) / u64::from(a)) as u32
        };
        Self {
            x0: scale(self.x0, from.0, to.0),
            x1: scale(self.x1, from.0, to.0),
            y0: scale(self.y0, from.1, to.1),
            y1: scale(self.y1, from.1, to.1),
        }
    }
    fn crop(self, image: &RgbaImageBuffer) -> Option<RgbaImageBuffer> {
        if self.x0 >= self.x1
            || self.y0 >= self.y1
            || self.x1 > image.width
            || self.y1 > image.height
        {
            return None;
        }
        let bytes = self.width() as usize * 4;
        let mut out = Vec::with_capacity(bytes * self.height() as usize);
        for y in self.y0..self.y1 {
            let start = (y as usize * image.width as usize + self.x0 as usize) * 4;
            out.extend_from_slice(image.pixels.get(start..start + bytes)?);
        }
        RgbaImageBuffer::from_raw(self.width(), self.height(), out).ok()
    }
}

struct Source {
    pixels: Arc<RgbaImageBuffer>,
    preview: Arc<RenderImage>,
    candidates: Vec<Rect>,
}

#[derive(Default)]
pub(super) struct SelectionPanel {
    key: Option<(u64, u64, bool, String)>,
    image: Option<Source>,
    model: Option<AiModelPreset>,
    bounds: Rc<Cell<Bounds<Pixels>>>,
    drag: Option<(Pos, Pos)>,
    rect: Option<Rect>,
    baseline: HashMap<AiModelPreset, OnnxInferenceOutput>,
    result: Option<OnnxInferenceOutput>,
    requested: Option<Rect>,
    task: Option<Task<()>>,
    error: Option<String>,
}

fn image_point(position: Point<Pixels>, bounds: Bounds<Pixels>, size: Pos) -> Pos {
    let map = |d: Pixels, span: Pixels, n: u32| {
        ((f32::from(d) / f32::from(span).max(1.)).clamp(0., 1.) * n as f32).round() as u32
    };
    (
        map(position.x - bounds.origin.x, bounds.size.width, size.0),
        map(position.y - bounds.origin.y, bounds.size.height, size.1),
    )
}

impl SelectionPanel {
    fn reset_result(&mut self) {
        // A synchronous ONNX call cannot be interrupted. Keep its task until
        // it exits and only queue the most recent crop for the current image.
        self.requested = None;
        self.result = None;
        self.error = None;
    }

    fn complete_score(
        &mut self,
        model: AiModelPreset,
        crop: Option<Rect>,
        result: Result<OnnxInferenceOutput, String>,
        lang: Lang,
    ) -> Option<Rect> {
        self.task = None;
        let current = self.model == Some(model) && self.requested.is_some();
        match (crop, result) {
            (None, Ok(full)) => {
                self.baseline.insert(model, full);
            }
            (Some(rect), Ok(out)) if current && Some(rect) == self.requested => {
                self.requested = None;
                if self
                    .baseline
                    .get(&model)
                    .is_some_and(|full| full.model_name == out.model_name)
                {
                    self.result = Some(out);
                } else {
                    self.baseline.remove(&model);
                    self.error = Some(
                        tr(
                            lang,
                            "推理后端发生变化，请重新检测。",
                            "Backend changed. Run again.",
                        )
                        .into(),
                    );
                }
            }
            (_, Err(error)) if current && (crop.is_none() || crop == self.requested) => {
                self.requested = None;
                self.baseline.remove(&model);
                self.error = Some(error);
            }
            _ => {} // The crop or model was changed, or the user pressed Stop.
        }
        self.requested
    }
    fn visible_rect(&self) -> Option<Rect> {
        self.drag
            .map(|(a, b)| Rect::between(a, b))
            .filter(|r| r.width() > 0 && r.height() > 0)
            .or(self.rect)
    }
    fn coords(&self, pos: Point<Pixels>) -> Pos {
        let Some(image) = &self.image else {
            return (0, 0);
        };
        image_point(
            pos,
            self.bounds.get(),
            (image.pixels.width, image.pixels.height),
        )
    }
    fn anchor(&self, p: Pos) -> Pos {
        let (Some(r), Some(image)) = (self.rect, &self.image) else {
            return p;
        };
        let sz = self.bounds.get().size;
        let near =
            |coord: u32, left: u32, right: u32, width: u32, display: Pixels| {
                let dl = coord.abs_diff(left);
                let dr = coord.abs_diff(right);
                (dl.min(dr) as f32 * f32::from(display) <= 8. * width as f32)
                    .then_some(if dl < dr { right } else { left })
            };
        near(p.0, r.x0, r.x1, image.pixels.width, sz.width)
            .zip(near(p.1, r.y0, r.y1, image.pixels.height, sz.height))
            .unwrap_or(p)
    }
}

impl AuthenticityModalView {
    pub(super) fn leave_selection(&mut self) {
        if self.selection.key.is_none() {
            return;
        }
        if let Some(image) = self.selection.image.take() {
            self.stale_images.push(image.preview);
        }
        self.selection = SelectionPanel::default();
    }

    fn prepare_selection(
        &mut self,
        key: (u64, u64, bool, String),
        screenshot: bool,
        lang: Lang,
        cx: &mut Context<Self>,
    ) {
        self.leave_selection();
        self.selection.key = Some(key);
        let Some(pixels) = self
            .current_pixels(cx)
            .filter(|p| p.width > 0 && p.height > 0)
        else {
            self.selection.error =
                Some(tr(lang, "当前图片无法解码。", "Could not decode this image.").into());
            return;
        };
        self.selection.task = Some(cx.spawn(async move |this, cx| {
            let (pixels, thumb, rects) = cx
                .background_executor()
                .spawn(async move {
                    let thumb = make_preview_thumbnail(&pixels, 1100);
                    let rects = layout::proposals(&thumb, screenshot)
                        .into_iter()
                        .map(|r| {
                            r.scaled((thumb.width, thumb.height), (pixels.width, pixels.height))
                        })
                        .collect::<Vec<_>>();
                    (Arc::new(pixels), thumb, rects)
                })
                .await;
            let _ = this.update(cx, |view, cx| {
                let s = &mut view.selection;
                s.rect = rects.first().copied();
                s.image = Some(Source {
                    pixels,
                    preview: rgba_to_render_image(&thumb),
                    candidates: rects,
                });
                s.task = None;
                cx.notify();
            });
        }));
    }

    fn check_selection(&mut self, rect: Rect, cx: &mut Context<Self>) {
        let s = &mut self.selection;
        let (Some(image), Some(model)) = (&s.image, s.model) else {
            return;
        };
        let pixels = image.pixels.clone();
        s.reset_result();
        s.rect = Some(rect);
        s.requested = Some(rect);
        if s.task.is_some() {
            cx.notify();
            return;
        }
        let prefs = &self.store.read(cx).prefs;
        let path = prefs.ai_custom_model_path.clone();
        let options = prefs.ai_inference_options();
        let lang = prefs.lang;
        // Score one input at a time. After computing the full image, recheck
        // which crop is requested before allocating its pixel buffer.
        let crop = s.baseline.contains_key(&model).then_some(rect);
        s.task = Some(cx.spawn(async move |this, cx| {
            let result = cx
                .background_executor()
                .spawn(async move {
                    let cropped = crop
                        .map(|r| {
                            r.crop(&pixels).ok_or_else(|| {
                                tr(lang, "请重新框选。", "Draw a new selection.").to_owned()
                            })
                        })
                        .transpose()?;
                    onnx_ai::run_onnx_ai_inference(
                        cropped.as_ref().unwrap_or(pixels.as_ref()),
                        model,
                        path.as_deref(),
                        options,
                    )
                })
                .await;
            let _ = this.update(cx, |view, cx| {
                if let Some(next) = view.selection.complete_score(model, crop, result, lang) {
                    view.check_selection(next, cx);
                } else {
                    cx.notify();
                }
            });
        }));
        cx.notify();
    }

    fn finish_selection(&mut self, ev: &MouseUpEvent, _: &mut Window, cx: &mut Context<Self>) {
        let s = &mut self.selection;
        if let Some((anchor, _)) = s.drag.take() {
            let rect = Rect::between(anchor, s.coords(ev.position));
            if rect.width() > 0 && rect.height() > 0 && s.rect != Some(rect) {
                s.rect = Some(rect);
                s.reset_result();
            }
            cx.notify();
        }
    }

    fn selection_plane(
        &self,
        source: &Source,
        area: (f32, f32),
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let (ow, oh) = (source.pixels.width as f32, source.pixels.height as f32);
        let scale = (area.0 / ow).min(area.1 / oh);
        let (w, h) = ((ow * scale).max(1.), (oh * scale).max(1.));
        let bounds = self.selection.bounds.clone();
        let mut plane = div()
            .relative()
            .flex_shrink_0()
            .w(px(w))
            .h(px(h))
            .overflow_hidden()
            .child(
                img(source.preview.clone())
                    .size_full()
                    .object_fit(ObjectFit::Fill),
            )
            .child(
                canvas(|_, _, _| (), move |b, _, _, _| bounds.set(b))
                    .absolute()
                    .inset_0(),
            );
        if let Some(rect) = self.selection.visible_rect() {
            let (l, t, r, b) = (
                rect.x0 as f32 * w / ow,
                rect.y0 as f32 * h / oh,
                rect.x1 as f32 * w / ow,
                rect.y1 as f32 * h / oh,
            );
            let shade = |x, y, dx, dy| {
                div()
                    .absolute()
                    .left(px(x))
                    .top(px(y))
                    .w(px(dx))
                    .h(px(dy))
                    .bg(hexa_hsla(0x0810_208e))
            };
            plane = plane
                .child(shade(0., 0., w, t))
                .child(shade(0., b, w, h - b))
                .child(shade(0., t, l, b - t))
                .child(shade(r, t, w - r, b - t))
                .child(
                    div()
                        .absolute()
                        .left(px(l))
                        .top(px(t))
                        .w(px(r - l))
                        .h(px(b - t))
                        .border_2()
                        .border_color(hexa_hsla(0x42e6_eeff)),
                );
            for (x, y) in [(l, t), (r, t), (l, b), (r, b)] {
                plane = plane.child(
                    div()
                        .absolute()
                        .left(px(x - 4.))
                        .top(px(y - 4.))
                        .size(px(8.))
                        .rounded(px(2.))
                        .bg(hexa_hsla(0xffff_ffff))
                        .border_1()
                        .border_color(theme.accent),
                );
            }
        }
        div()
            .w(px(area.0))
            .h(px(area.1))
            .flex()
            .items_center()
            .justify_center()
            .flex_shrink_0()
            .bg(theme.stage_bg)
            .rounded(px(10.))
            .overflow_hidden()
            .child(
                plane
                    .cursor_crosshair()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|view, ev: &MouseDownEvent, _, cx| {
                            let s = &mut view.selection;
                            let p = s.coords(ev.position);
                            s.drag = Some((s.anchor(p), p));
                            cx.stop_propagation();
                            cx.notify();
                        }),
                    )
                    .on_mouse_move(cx.listener(|view, ev: &MouseMoveEvent, _, cx| {
                        let s = &mut view.selection;
                        if let Some((a, b)) = s.drag {
                            let p = s.coords(ev.position);
                            if ev.pressed_button != Some(MouseButton::Left) {
                                s.drag = None
                            } else if b != p {
                                s.drag = Some((a, p))
                            } else {
                                return;
                            }
                            cx.notify();
                        }
                    }))
                    .on_mouse_up(MouseButton::Left, cx.listener(Self::finish_selection))
                    .on_mouse_up_out(MouseButton::Left, cx.listener(Self::finish_selection)),
            )
    }

    pub(super) fn render_selection(
        &mut self,
        report: &AuthenticityReport,
        lang: Lang,
        theme: &ThemeColors,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let hint = report
            .ai_report
            .evidence
            .iter()
            .any(|e| e.kind == AiEvidenceKind::Screenshot);
        let store = self.store.read(cx);
        let Some(tab) = store.active_tab() else {
            return div();
        };
        let key = (
            tab.id,
            tab.content_revision,
            tab.mod_decode.is_some(),
            store.prefs.ai_neural_config_key(),
        );
        let preferred = store.prefs.ai_model_preset;
        let available =
            onnx_ai::cached_runnable_presets(store.prefs.ai_custom_model_path.as_deref());
        if self.selection.key.as_ref() != Some(&key) {
            self.prepare_selection(key, hint, lang, cx);
        }
        if self.selection.image.is_none() {
            let message = self.selection.error.as_deref().unwrap_or_else(|| {
                tr(
                    lang,
                    "正在查找截图里的图片区域…",
                    "Looking for pictures inside the screenshot…",
                )
            });
            return div()
                .p(px(18.))
                .text_sm()
                .text_color(theme.text_secondary)
                .child(message.to_owned());
        }
        let model = self
            .selection
            .model
            .filter(|m| available.contains(m))
            .or_else(|| available.contains(&preferred).then_some(preferred))
            .or_else(|| available.first().copied());
        if model != self.selection.model {
            self.selection.reset_result();
            self.selection.model = model;
        }
        let panel = &self.selection;
        let Some(image) = &panel.image else {
            return div();
        };
        let ready = model.is_some() && onnx_ai::is_runtime_installed();
        let mut models = div().flex().items_center().flex_wrap().gap(px(5.));
        if ready {
            models = models.child(div().text_color(theme.text_secondary).child(tr(
                lang,
                "检测模型",
                "Model",
            )));
            for (i, preset) in available.into_iter().enumerate() {
                let selected = Some(preset) == model;
                let chip = segmented_pill_item(
                    ("selection-preset", i),
                    onnx_preset_chip_labels(preset, lang).0,
                    selected,
                    theme,
                )
                .px(px(9.))
                .bg(if selected {
                    theme.accent_soft
                } else {
                    theme.subcard_bg
                });
                models = models.child(if selected {
                    chip
                } else {
                    chip.on_click(cx.listener(move |view, _, _, cx| {
                        view.selection.model = Some(preset);
                        view.selection.reset_result();
                        cx.notify();
                    }))
                });
            }
        } else {
            let message = tr(
                lang,
                "可先框选预览。检测前请到「真伪取证 → AI 模型」安装运行库和模型。",
                "You can preview crops. Install the runtime and a model in Forensics → AI to score them.",
            );
            models = models.child(div().text_color(theme.warning).child(message));
        }
        let body = (MODAL_WIDTH.min(f32::from(window.viewport_size().width) - 32.) - 42.).max(1.);
        let stacked = body < 700.;
        let width = if stacked { body } else { body - 325. };
        let height =
            (clamp_modal_height(f32::from(window.viewport_size().height)) - 286.).clamp(270., 415.);
        let note = if hint {
            tr(
                lang,
                "文件有截图线索。界面、文字和气泡可能影响全图分数。",
                "Screenshot indicators found. UI and text can affect the full-image score.",
            )
        } else if !image.candidates.is_empty() {
            tr(
                lang,
                "画面中可能嵌有图片，仅凭布局无法确认是截图。",
                "The layout suggests embedded pictures, but it cannot confirm a screenshot.",
            )
        } else {
            tr(
                lang,
                "未发现明确的截图线索。仍可单独检测感兴趣的区域。",
                "No clear screenshot indicators. You can still inspect a region separately.",
            )
        };
        let mut controls = div()
            .flex()
            .flex_col()
            .gap(px(10.))
            .flex_1()
            .min_w_0()
            .child(div().font(ui_font_semibold()).text_sm().child(tr(
                lang,
                "截图中的图片",
                "Pictures inside screenshots",
            )))
            .child(
                div()
                    .text_color(theme.text_secondary)
                    .line_height(px(17.))
                    .child(note),
            );
        if !image.candidates.is_empty() {
            let mut row = div().flex().gap(px(5.)).flex_wrap();
            for (i, &rect) in image.candidates.iter().enumerate() {
                let name = match lang {
                    Lang::Zh => format!("候选 {}", i + 1),
                    Lang::En => format!("Area {}", i + 1),
                };
                row = row.child(
                    compact_button_with_icon(
                        ("selection-guess", i),
                        IconName::Scan,
                        name,
                        ButtonVariant::Secondary,
                        panel.rect == Some(rect),
                        theme,
                    )
                    .px(px(7.))
                    .on_click(cx.listener(move |view, _, _, cx| {
                        view.selection.rect = Some(rect);
                        view.selection.reset_result();
                        if ready {
                            view.check_selection(rect, cx);
                        }
                        cx.notify();
                    })),
                );
            }
            controls = controls
                .child(div().text_color(theme.text_secondary).child(if ready {
                    tr(
                        lang,
                        "按布局推测，点击检测。请核对选框。",
                        "Layout guesses. Click to score, then check the crop.",
                    )
                } else {
                    tr(lang, "按布局推测，点击选中。", "Select a suggested crop.")
                }))
                .child(row);
        } else {
            controls = controls.child(div().text_color(theme.text_muted).child(tr(
                lang,
                "未找到清晰的内嵌图边界，请手动框选。",
                "No clear picture boundary. Draw a selection.",
            )));
        }
        let mut card = div()
            .flex()
            .flex_col()
            .w_full()
            .gap(px(8.))
            .p(px(11.))
            .rounded(px(10.))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(theme.border_subtle);
        if let Some(rect) = panel.visible_rect() {
            card = card.child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(div().font(mono_font()).text_size(px(11.)).child(format!(
                        "({}, {})  {}",
                        rect.x0,
                        rect.y0,
                        rect.dimensions()
                    )))
                    .child(
                        compact_button_with_icon(
                            "selection-clear",
                            IconName::X,
                            tr(lang, "清除", "Clear"),
                            ButtonVariant::Ghost,
                            false,
                            theme,
                        )
                        .px(px(4.))
                        .h(px(24.))
                        .on_click(cx.listener(|view, _, _, cx| {
                            view.selection.rect = None;
                            view.selection.reset_result();
                            cx.notify();
                        })),
                    ),
            );
            if rect.width().min(rect.height()) < 96 {
                card = card.child(div().text_color(theme.warning).child(tr(
                    lang,
                    "选区过小，放大后分数可能不稳定。",
                    "Small crops may yield unstable scores after upscaling.",
                )));
            }
            if panel.requested.is_some() {
                card = card.child(
                    compact_button_with_icon(
                        "selection-cancel",
                        IconName::X,
                        tr(lang, "检测中 · 停止", "Checking · Stop"),
                        ButtonVariant::Secondary,
                        false,
                        theme,
                    )
                    .on_click(cx.listener(|view, _, _, cx| {
                        view.selection.reset_result();
                        cx.notify();
                    })),
                );
            } else if ready && panel.drag.is_none() {
                if let (Some(full), Some(crop)) =
                    (model.and_then(|p| panel.baseline.get(&p)), &panel.result)
                {
                    let points = |v: f32| (v * 1000.).round() as i32;
                    let full_points = points(full.ai_probability);
                    let crop_points = points(crop.ai_probability);
                    let score = |label: &'static str, value: i32, color: Hsla, signed: bool| {
                        let value = value as f32 / 10.;
                        let text = if signed && value > 0. {
                            format!("+{value:.1}")
                        } else {
                            format!("{value:.1}")
                        };
                        div()
                            .flex()
                            .flex_col()
                            .flex_1()
                            .gap(px(4.))
                            .child(div().text_color(theme.text_secondary).child(label))
                            .child(
                                div()
                                    .font(ui_font_semibold())
                                    .text_color(color)
                                    .text_size(px(21.))
                                    .child(text),
                            )
                    };
                    card = card
                        .child(
                            div()
                                .text_color(theme.text_muted)
                                .text_size(px(11.))
                                .truncate()
                                .child(format!(
                                    "{} · {}",
                                    super::batch::score_label(model, lang),
                                    crop.model_name
                                )),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(8.))
                                .child(score(
                                    tr(lang, "全图分数", "Full score"),
                                    full_points,
                                    theme.text_primary,
                                    false,
                                ))
                                .child(score(
                                    tr(lang, "选区分数", "Crop score"),
                                    crop_points,
                                    theme.accent,
                                    false,
                                ))
                                .child(score(
                                    tr(lang, "选区变化", "Difference"),
                                    crop_points - full_points,
                                    theme.text_primary,
                                    true,
                                )),
                        );
                }
                if let Some(e) = panel.error.as_ref() {
                    card = card.child(
                        div()
                            .text_color(theme.danger)
                            .child(truncate_display_label(e, 140)),
                    );
                }
                card = card.child(
                    compact_button_with_icon(
                        "selection-check",
                        IconName::Scan,
                        tr(lang, "对比选区和全图", "Compare selection with full image"),
                        ButtonVariant::Primary,
                        false,
                        theme,
                    )
                    .on_click(cx.listener(move |view, _, _, cx| view.check_selection(rect, cx))),
                );
            }
        } else {
            card = card.child(div().text_color(theme.text_secondary).child(tr(
                lang,
                "在预览图上拖出一个矩形即可开始。",
                "Drag a rectangle on the image to begin.",
            )));
        }
        let meaning = match model {
            Some(AiModelPreset::AiDeepfakeReal3Class) => tr(lang,
                "三分类分数合计 AI 生成与换脸两项，单看总分无法区分。",
                "This score combines AI generation and face swaps. The total cannot distinguish them."),
            Some(AiModelPreset::DeepfakeV2Int8) => tr(lang,
                "该模型检测人脸换脸，选区无人脸时请谨慎解读。",
                "This model detects face swaps. Use caution if the crop contains no face."),
            Some(AiModelPreset::Custom) => tr(lang,
                "分数含义取决于自定义模型及所选输出类别。",
                "The score depends on your model and selected output class."),
            Some(_) => tr(lang,
                "分数越高，模型越倾向于 AI 生成。",
                "Higher scores suggest stronger AI signals."),
            None => "",
        };
        let caution = tr(
            lang,
            "选区单独送检，裁切和缩放也会影响分数，分差无法证明局部造假。",
            "The crop is scored separately. Framing and scale can affect scores, so a difference cannot prove editing.",
        );
        controls = controls.child(card).child(
            div()
                .text_color(theme.text_muted)
                .line_height(px(17.))
                .child(format!("{meaning} {caution}")),
        );
        let instructions = tr(
            lang,
            "拖动鼠标框选图片，拖住任一角调整大小。在其他位置重新拖动可换选区。检测不会修改原图或报告。",
            "Drag to select, resize from any corner or drag elsewhere to redraw. Your image and report stay unchanged.",
        );
        div()
            .flex()
            .flex_col()
            .gap(px(10.))
            .text_xs()
            .text_color(theme.text_primary)
            .child(div().text_size(px(16.)).font(ui_font_semibold()).child(tr(
                lang,
                "框选检测",
                "Inspect a selection",
            )))
            .child(div().text_color(theme.text_secondary).child(instructions))
            .child(models)
            .child(
                div()
                    .flex()
                    .w_full()
                    .gap(px(14.))
                    .when(stacked, |el| el.flex_col())
                    .child(self.selection_plane(image, (width, height), theme, cx))
                    .child(controls),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_latest_requested_crop_can_publish_a_score() {
        let model = AiModelPreset::AiDeepfakeReal3Class;
        let first = Rect::between((0, 0), (90, 90));
        let last = Rect::between((10, 10), (100, 100));
        let mut panel = SelectionPanel {
            model: Some(model),
            requested: Some(last),
            ..Default::default()
        };
        let score = |name: &str| {
            Ok(OnnxInferenceOutput {
                model_id: "test".into(),
                model_name: name.into(),
                ai_probability: 0.6,
                real_probability: 0.4,
                tta_crops: 1,
                inference_ms: 5,
            })
        };
        assert_eq!(
            panel.complete_score(model, None, score("CPU"), Lang::En),
            Some(last)
        );
        assert!(panel.baseline.contains_key(&model));
        assert_eq!(
            panel.complete_score(model, Some(first), score("CPU"), Lang::En),
            Some(last)
        );
        assert!(panel.result.is_none());
        assert_eq!(
            panel.complete_score(model, Some(last), score("CPU"), Lang::En),
            None
        );
        assert!(panel.result.is_some());
        panel.requested = Some(first);
        panel.reset_result();
        assert_eq!(
            panel.complete_score(model, Some(first), Err("stale".into()), Lang::En),
            None
        );
        assert!(panel.result.is_none() && panel.error.is_none());
        panel.requested = Some(last);
        assert_eq!(
            panel.complete_score(model, Some(last), score("GPU"), Lang::En),
            None
        );
        assert!(panel.error.is_some() && panel.baseline.is_empty());
    }

    #[test]
    fn mouse_geometry_uses_drawn_image_bounds_and_clamps_release() {
        let bounds = gpui::bounds(point(px(103.), px(71.)), gpui::size(px(200.), px(100.)));
        assert_eq!(
            image_point(point(px(153.), px(121.)), bounds, (1200, 600)),
            (300, 300)
        );
        assert_eq!(
            image_point(point(px(0.), px(900.)), bounds, (1200, 600)),
            (0, 600)
        );
    }
    #[test]
    fn crop_preserves_original_rgba_and_reverse_drag_edges() {
        let rect = Rect::between((4, 3), (1, 2));
        let image = RgbaImageBuffer::from_raw(4, 3, (0..48).collect()).unwrap();
        let out = rect.crop(&image).unwrap();
        assert_eq!((out.width, out.height), (3, 1));
        assert_eq!(out.pixels, image.pixels[36..48]);
        assert_eq!(
            rect.scaled((4, 3), (40, 60)),
            Rect::between((10, 40), (40, 60))
        );
        assert!(Rect::between((4, 3), (5, 9)).crop(&image).is_none());
        assert!(Rect::between((3, 2), (3, 1)).crop(&image).is_none());
    }
}
