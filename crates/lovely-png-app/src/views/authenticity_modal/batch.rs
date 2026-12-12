//! Local batch review. The active document and detection settings stay untouched.
use super::*;
use crate::onnx_ai::{self, AiModelPreset};
use crate::views::expert_mode::onnx_preset_chip_labels;
use gpui::Task;
use std::collections::HashMap;
use std::path::PathBuf;

mod analysis;
pub(super) use analysis::WordSource;
use analysis::{Kind, Link, Record, Results, Settings, EXTENSIONS, LIMIT};

impl BatchPanel {
    pub(super) fn word_count(&self) -> usize {
        if self.activity != Activity::Idle {
            return 0;
        }
        self.data.rows.iter().filter(|r| r.result.is_ok()).count()
    }

    pub(super) fn word_sources(&self) -> Vec<WordSource> {
        self.data
            .rows
            .iter()
            .filter_map(|row| WordSource::new(row, self.data.requested_model))
            .collect()
    }
}

const PAGE: usize = 6;

#[derive(Default)]
pub(super) struct BatchPanel {
    data: Results,
    page: usize,
    graph: bool,
    job: Option<Task<()>>,
    activity: Activity,
    notice: Option<String>,
    textures: HashMap<usize, Arc<RenderImage>>,
}

#[derive(Default, Eq, PartialEq)]
enum Activity {
    #[default]
    Idle,
    Picking,
    Scanning,
    Saving,
}

enum Update {
    Start(usize),
    Row(Box<Record>),
    Notice(String),
}

fn choose(folder: bool, lang: Lang) -> Result<Option<Vec<PathBuf>>, String> {
    // Native Windows dialogs need a clean COM apartment.
    let selection = std::thread::spawn(move || {
        let dialog = rfd::FileDialog::new();
        if folder {
            dialog
                .set_title(tr(lang, "选择图片文件夹", "Choose an image folder"))
                .pick_folder()
                .map(|dir| vec![dir])
        } else {
            dialog
                .set_title(tr(lang, "选择要检查的图片", "Choose images to review"))
                .add_filter(tr(lang, "图片", "Images"), EXTENSIONS)
                .pick_files()
        }
    })
    .join()
    .map_err(|_| tr(lang, "选择窗口无法打开", "Could not open dialog"))?;
    let Some(mut paths) = selection else {
        return Ok(None);
    };
    if folder {
        paths = analysis::folder_paths(&paths[0])?
    }
    paths.sort();
    paths.dedup();
    if paths.is_empty() {
        return Err(tr(
            lang,
            "该文件夹下没有支持的图片。",
            "No supported images in this folder.",
        )
        .into());
    }
    if paths.len() > LIMIT {
        return Err(match lang {
            Lang::Zh => format!("一次最多检查 {LIMIT} 张图片，请分批选择。"),
            Lang::En => format!("Select up to {LIMIT} images at a time."),
        });
    }
    Ok(Some(paths))
}

fn save(json: Vec<u8>, lang: Lang) -> Result<Option<String>, String> {
    let picked = std::thread::spawn(move || {
        rfd::FileDialog::new()
            .set_title(tr(
                lang,
                "导出批量检查与图片关系",
                "Export batch and image links",
            ))
            .add_filter("JSON", &["json"])
            .set_file_name("LovelyPNG-batch.json")
            .save_file()
    })
    .join()
    .map_err(|_| tr(lang, "保存窗口无法打开", "Could not open save dialog"))?;
    let Some(path) = picked else {
        return Ok(None);
    };
    write_export(path, &json, lang)?;
    Ok(Some(
        tr(
            lang,
            "已导出批量检查与关联结果",
            "Batch results and links exported",
        )
        .into(),
    ))
}

fn write_export(mut path: PathBuf, json: &[u8], lang: Lang) -> Result<(), String> {
    use std::io::Write;
    match path.extension() {
        None => {
            // The dialog has not confirmed overwriting this suffixed path.
            path.set_extension("json");
            std::fs::File::create_new(path).and_then(|mut file| file.write_all(json))
        }
        Some(ext) if ext.eq_ignore_ascii_case("json") => std::fs::write(path, json),
        _ => return Err(tr(lang, "请使用 .json 扩展名", "Use a .json file name").into()),
    }
    .map_err(|e| e.to_string())
}

impl AuthenticityModalView {
    fn clear_batch_textures(&mut self) {
        self.stale_images
            .extend(self.batch.textures.drain().map(|(_, image)| image));
    }

    pub(super) fn leave_batch(&mut self) {
        // Drop the async receiver to stop between files. Keep the small CPU
        // previews and rows so a user can inspect another tool and come back.
        self.batch.job = None;
        self.batch.activity = Activity::Idle;
        self.clear_batch_textures();
    }

    fn start_batch(&mut self, folder: bool, preset: Option<AiModelPreset>, cx: &mut Context<Self>) {
        if self.batch.activity != Activity::Idle {
            return;
        }
        let prefs = &self.store.read(cx).prefs;
        let cfg = Settings {
            preset,
            custom: prefs.ai_custom_model_path.clone(),
            options: prefs.ai_inference_options(),
            lang: prefs.lang,
        };
        let options = cfg.options;
        self.batch.activity = Activity::Picking;
        self.batch.notice = None;
        let (tx, rx) = async_channel::bounded(2);
        cx.background_executor()
            .spawn(async move {
                let paths = match choose(folder, cfg.lang) {
                    Ok(Some(paths)) => paths,
                    Ok(None) => return,
                    Err(e) => {
                        let _ = tx.send(Update::Notice(e)).await;
                        return;
                    }
                };
                if tx.send(Update::Start(paths.len())).await.is_err() {
                    return;
                }
                for path in paths {
                    if tx.is_closed() {
                        break;
                    }
                    let entry = analysis::analyze(&path, &cfg);
                    if tx.send(Update::Row(Box::new(entry))).await.is_err() {
                        break;
                    }
                }
            })
            .detach();
        self.batch.job = Some(cx.spawn(async move |this, cx| {
            while let Ok(event) = rx.recv().await {
                if this
                    .update(cx, |view, cx| {
                        match event {
                            Update::Start(total) => {
                                view.clear_batch_textures();
                                view.batch.activity = Activity::Scanning;
                                view.batch.data = Results {
                                    total,
                                    requested_model: preset,
                                    requested_backend: options.backend,
                                    tta: options.tta,
                                    ..Default::default()
                                };
                                view.batch.page = 0;
                                view.batch.graph = false;
                            }
                            Update::Row(record) => view.batch.data.add(*record),
                            Update::Notice(text) => view.batch.notice = Some(text),
                        }
                        cx.notify();
                    })
                    .is_err()
                {
                    return;
                }
            }
            let _ = this.update(cx, |view, cx| {
                view.batch.activity = Activity::Idle;
                cx.notify();
            });
        }));
        cx.notify();
    }

    fn export_batch(&mut self, cx: &mut Context<Self>) {
        let lang = self.store.read(cx).prefs.lang;
        let json = self.batch.data.export();
        self.batch.notice = None;
        self.batch.activity = Activity::Saving;
        self.batch.job = Some(cx.spawn(async move |this, cx| {
            let status = cx
                .background_executor()
                .spawn(async move {
                    json.and_then(|bytes| save(bytes, lang))
                        .unwrap_or_else(Some)
                })
                .await;
            let _ = this.update(cx, |view, cx| {
                view.batch.notice = status;
                view.batch.activity = Activity::Idle;
                cx.notify();
            });
        }));
        cx.notify();
    }

    pub(super) fn render_batch(
        &mut self,
        lang: Lang,
        theme: &ThemeColors,
        _window: &Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let prefs = &self.store.read(cx).prefs;
        let b = &mut self.batch;
        let data = &b.data;
        let n = data.rows.len();
        let (preset, backend) = if b.activity == Activity::Scanning {
            (data.requested_model, data.requested_backend)
        } else {
            let available = onnx_ai::cached_runnable_presets(prefs.ai_custom_model_path.as_deref());
            let preset = if !onnx_ai::is_runtime_installed() {
                None
            } else if available.contains(&prefs.ai_model_preset) {
                Some(prefs.ai_model_preset)
            } else {
                available.first().copied()
            };
            (preset, prefs.ai_backend)
        };
        let mut buttons = div().flex().items_center().gap(px(6.)).flex_wrap();
        if b.activity == Activity::Saving {
            buttons = buttons.child(tr(lang, "正在导出…", "Exporting…"));
        } else if b.activity == Activity::Picking {
            buttons = buttons.child(tr(lang, "正在选择…", "Selecting…"));
        } else if b.activity == Activity::Scanning {
            buttons = buttons.child(
                compact_button_with_icon(
                    "batch-stop",
                    IconName::X,
                    tr(lang, "停止", "Stop"),
                    ButtonVariant::Secondary,
                    false,
                    theme,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.batch.job = None;
                    this.batch.activity = Activity::Idle;
                    cx.notify();
                })),
            );
        } else {
            for (folder, id, ic, title) in [
                (
                    false,
                    "batch-files",
                    IconName::Image,
                    tr(lang, "多选图片", "Choose images"),
                ),
                (
                    true,
                    "batch-folder",
                    IconName::FolderOpen,
                    tr(lang, "选择文件夹", "Choose folder"),
                ),
            ] {
                let variant = if folder {
                    ButtonVariant::Secondary
                } else {
                    ButtonVariant::Primary
                };
                buttons = buttons.child(
                    compact_button_with_icon(id, ic, title, variant, false, theme).on_click(
                        cx.listener(move |this, _, _, cx| this.start_batch(folder, preset, cx)),
                    ),
                );
            }
            if n > 0 {
                buttons = buttons
                    .child(
                        compact_button_with_icon(
                            "batch-export",
                            IconName::Download,
                            tr(lang, "导出 JSON", "Export JSON"),
                            ButtonVariant::Secondary,
                            false,
                            theme,
                        )
                        .on_click(cx.listener(|this, _, _, cx| this.export_batch(cx))),
                    )
                    .child(
                        compact_button_with_icon(
                            "batch-clear",
                            IconName::X,
                            tr(lang, "清空列表", "Clear list"),
                            ButtonVariant::Ghost,
                            false,
                            theme,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.clear_batch_textures();
                            this.batch = Default::default();
                            cx.notify();
                        })),
                    );
            }
        }
        let engine = match preset {
            Some(model) => format!(
                "{} · {}",
                onnx_preset_chip_labels(model, lang).0,
                backend.label()
            ),
            None => tr(
                lang,
                "未安装模型或运行库，仅查标记和图片关联",
                "Model or runtime missing. Markers and links only.",
            )
            .into(),
        };
        let engine = if n > 0 && b.activity != Activity::Scanning {
            format!("{} · {engine}", tr(lang, "下次检测", "Next scan"))
        } else {
            engine
        };
        let note = tr(lang,
            "单模型分数仅供筛查，截图、压缩和缩放均可能影响结果。仅检查所选目录这一层，动图只比较一个解码帧。",
            "Single-model scores are for screening. Screenshots, resizing and compression can affect them. Top-level files and one decoded frame only.");
        let mut root = div()
            .flex()
            .flex_col()
            .gap(px(10.))
            .w_full()
            .min_w_0()
            .text_xs()
            .text_color(theme.text_primary)
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(8.))
                    .flex_wrap()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(9.))
                            .child(div().font(ui_font_semibold()).text_size(px(16.)).child(tr(
                                lang,
                                "批量鉴定",
                                "Batch review",
                            )))
                            .child(pill_badge(engine, theme.accent_soft, theme.accent)),
                    )
                    .child(buttons),
            )
            .child(
                div()
                    .text_color(theme.text_secondary)
                    .line_height(px(17.))
                    .child(note),
            );
        if let Some(msg) = &b.notice {
            root = root.child(div().text_color(theme.info).child(msg.clone()));
        }
        if data.total == 0 {
            let heading = tr(
                lang,
                "检查一组图片，找出相同文件和相似版本",
                "Review images for duplicates and similar versions",
            );
            let supported = tr(
                lang,
                "支持 PNG、JPG、WebP、BMP、GIF 和 TIFF，最多 1,024 张，每个文件不超过 128 MiB。",
                "PNG, JPG, WebP, BMP, GIF and TIFF. Up to 1,024 images, 128 MiB per file.",
            );
            let privacy = tr(
                lang,
                "图片在本机处理。离开此页将停止检测，已完成的结果会保留在当前窗口。",
                "Runs locally. Leaving stops the scan and keeps completed rows in this window.",
            );
            return root.child(
                div()
                    .w_full()
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap(px(10.))
                    .py(px(55.))
                    .bg(theme.subcard_bg)
                    .rounded(px(10.))
                    .border_1()
                    .border_color(theme.border_subtle)
                    .child(icon(IconName::Layers, 29., theme.accent))
                    .child(div().font(ui_font_semibold()).text_sm().child(heading))
                    .child(div().text_color(theme.text_secondary).child(supported))
                    .child(div().text_color(theme.text_secondary).child(privacy)),
            );
        }
        let errors = data
            .rows
            .iter()
            .filter(|r| !r.result.as_ref().is_ok_and(|f| f.model_error.is_none()))
            .count();
        let label = match lang {
            Lang::Zh => format!("{} / {} 张 · {} 项失败", n, data.total, errors),
            Lang::En => format!("{} / {} files · {} errors", n, data.total, errors),
        };
        let mut selector = segmented_pill_container(theme);
        for (graph, id, label) in [
            (
                false,
                "batch-table",
                tr(lang, "检测结果", "Files").to_string(),
            ),
            (
                true,
                "batch-links",
                format!(
                    "{} ({})",
                    tr(lang, "图片关系图", "Image links"),
                    data.links.len()
                ),
            ),
        ] {
            selector = selector.child(
                segmented_pill_item(id, label, b.graph == graph, theme).on_click(cx.listener(
                    move |this, _, _, cx| {
                        if this.batch.graph != graph {
                            this.clear_batch_textures();
                            this.batch.graph = graph;
                            this.batch.page = 0;
                            cx.notify();
                        }
                    },
                )),
            );
        }
        let count = if b.graph { data.links.len() } else { n };
        let pages = count.div_ceil(PAGE).max(1);
        let pager = Self::batch_pager(b.page, pages, theme, cx);

        let partial = b.activity != Activity::Scanning && n < data.total;
        root = root
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(8.))
                    .flex_wrap()
                    .child(selector)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(7.))
                            .child(div().font(ui_font_medium()).child(label))
                            .when(partial, |el| {
                                el.child(pill_badge(
                                    tr(lang, "部分结果", "Partial"),
                                    theme.warning_soft,
                                    theme.warning,
                                ))
                            }),
                    )
                    .child(pager),
            )
            .child(
                div()
                    .w_full()
                    .h(px(4.))
                    .bg(theme.track_bg)
                    .rounded(px(2.))
                    .child(
                        div()
                            .w(relative(n as f32 / data.total as f32))
                            .h_full()
                            .rounded(px(2.))
                            .bg(theme.accent),
                    ),
            );
        if b.graph {
            let note = tr(lang,
                "每张图最多连接前面最相似的一张。pHash、dHash 差异位数越少，画面越接近。连线不能证明哪张是原图或谁先发布。",
                "Each file links to its closest earlier match, if any. Lower hash distances indicate closer visual similarity. Links cannot prove origin or chronology.");
            root = root.child(
                div()
                    .text_color(theme.text_secondary)
                    .line_height(px(17.))
                    .child(note),
            );
            if count == 0 {
                root = root.child(
                    div()
                        .py(px(32.))
                        .text_center()
                        .text_color(theme.text_muted)
                        .child(tr(
                            lang,
                            "还没有找到足够相似的图片对。",
                            "No close matches among completed files.",
                        )),
                );
            }
        }
        for index in b.page * PAGE..count.min((b.page + 1) * PAGE) {
            let mut node = |i: usize| {
                let record = &data.rows[i];
                let preview = record.result.as_ref().ok().map(|finding| {
                    b.textures
                        .entry(i)
                        .or_insert_with(|| rgba_to_render_image(&finding.preview))
                        .clone()
                });
                file_node(record, preview, i, b.graph, theme)
            };
            let row = div()
                .w_full()
                .min_w_0()
                .flex()
                .items_center()
                .gap(px(10.))
                .p(px(8.))
                .rounded(px(9.))
                .bg(theme.subcard_bg)
                .border_1()
                .border_color(theme.border_subtle);
            root = root.child(if b.graph {
                let link = &data.links[index];
                row.child(node(link.left))
                    .child(edge(link, lang, theme))
                    .child(node(link.right))
            } else {
                row.child(node(index)).child(screening(
                    &data.rows[index],
                    data.requested_model,
                    lang,
                    theme,
                ))
            });
        }
        root
    }

    fn batch_pager(page: usize, pages: usize, theme: &ThemeColors, cx: &mut Context<Self>) -> Div {
        let mut result = div()
            .flex()
            .items_center()
            .gap(px(8.))
            .text_color(theme.text_secondary);
        if pages > 1 {
            for (id, icon, go) in [
                ("batch-prev", IconName::ChevronLeft, page.checked_sub(1)),
                (
                    "batch-next",
                    IconName::ChevronRight,
                    (page + 1 < pages).then_some(page + 1),
                ),
            ] {
                let control =
                    icon_only_button(id, icon, 15., ButtonVariant::Secondary, false, theme);
                result = result.child(if let Some(target) = go {
                    control.on_click(cx.listener(move |this, _, _, cx| {
                        this.clear_batch_textures();
                        this.batch.page = target;
                        cx.notify();
                    }))
                } else {
                    control.opacity(0.3)
                });
                if icon == IconName::ChevronLeft {
                    result = result.child(format!("{} / {}", page + 1, pages));
                }
            }
        }
        result
    }
}

fn file_node(
    row: &Record,
    preview: Option<Arc<RenderImage>>,
    i: usize,
    graph: bool,
    theme: &ThemeColors,
) -> Div {
    let mut file = div()
        .flex()
        .flex_col()
        .gap(px(4.))
        .flex_1()
        .min_w_0()
        .child(div().font(ui_font_semibold()).truncate().child(format!(
            "#{}  {}",
            i + 1,
            row.name
        )));
    match &row.result {
        Ok(info) => {
            file = file.child(
                div()
                    .truncate()
                    .text_size(px(11.))
                    .text_color(theme.text_secondary)
                    .child(format!(
                        "{}  {} × {}   {}",
                        info.format.label(),
                        info.width,
                        info.height,
                        format_bytes(info.bytes)
                    )),
            );
        }
        Err(err) => file = file.child(div().truncate().text_color(theme.danger).child(err.clone())),
    }
    // Graph rows can share a node, so avoid duplicate element IDs.
    let tile = if graph {
        div()
            .size(px(44.))
            .flex_shrink_0()
            .when_some(preview, |el, image| {
                el.child(
                    gpui::img(image)
                        .size_full()
                        .object_fit(gpui::ObjectFit::Contain),
                )
            })
    } else {
        render_checker_thumbnail(("batch-image", i), preview, 58., 44., theme)
    };
    div()
        .flex()
        .items_center()
        .gap(px(9.))
        .flex_1()
        .min_w_0()
        .child(tile)
        .child(file)
}

fn edge(link: &Link, lang: Lang, theme: &ThemeColors) -> Div {
    let (label, hint, color) = match link.kind {
        Kind::SameFile => (
            tr(lang, "文件相同", "Duplicate files"),
            "SHA-256".to_owned(),
            theme.teal,
        ),
        Kind::SameFrame => (
            tr(lang, "解码帧相同", "Same decoded frame"),
            tr(lang, "文件字节不同", "Bytes differ").into(),
            theme.teal,
        ),
        Kind::SimilarResized | Kind::Similar => {
            let label = if link.kind == Kind::SimilarResized {
                tr(lang, "疑似缩放版本", "Possible resize")
            } else {
                tr(lang, "画面相似，可能重编码", "Possible re-encode")
            };
            (
                label,
                format!(
                    "pHash {} · dHash {}",
                    link.phash_distance, link.dhash_distance
                ),
                theme.info,
            )
        }
    };
    let line = || div().flex_1().h(px(1.)).bg(color.opacity(0.55));
    div()
        .w(px(225.))
        .flex()
        .flex_col()
        .gap(px(3.))
        .items_center()
        .child(
            div()
                .flex()
                .items_center()
                .w_full()
                .gap(px(4.))
                .child(status_dot(color))
                .child(line())
                .child(pill_badge(label, color.opacity(0.10), color))
                .child(line())
                .child(status_dot(color)),
        )
        .child(
            div()
                .text_size(px(10.5))
                .text_color(theme.text_secondary)
                .child(hint),
        )
}

pub(super) fn score_label(preset: Option<AiModelPreset>, lang: Lang) -> &'static str {
    match preset {
        Some(AiModelPreset::AiDeepfakeReal3Class) => tr(lang, "AI 或换脸", "AI or swap"),
        Some(AiModelPreset::DeepfakeV2Int8) => tr(lang, "换脸信号", "Face swap"),
        Some(AiModelPreset::Custom) | None => tr(lang, "模型分数", "Model score"),
        _ => tr(lang, "AI 分数", "AI score"),
    }
}

fn screening(row: &Record, preset: Option<AiModelPreset>, lang: Lang, theme: &ThemeColors) -> Div {
    let Ok(info) = &row.result else {
        return pill_badge(
            tr(lang, "读取失败", "Read error"),
            theme.danger_soft,
            theme.danger,
        );
    };
    let mut signals = div()
        .flex()
        .items_center()
        .gap(px(6.))
        .flex_wrap()
        .justify_end();
    if info.generation_marker {
        signals = signals.child(pill_badge(
            tr(lang, "有生成标记", "Generation marker"),
            theme.warning_soft,
            theme.warning,
        ));
    }
    let hint = if info.screenshot_hint {
        tr(lang, "截屏线索", "Screenshot hint")
    } else if info.camera_hint {
        tr(lang, "相机信息", "Camera metadata")
    } else if info.flat_or_small {
        tr(lang, "平面或小图", "Graphic or small")
    } else {
        ""
    };
    if !hint.is_empty() {
        signals = signals.child(pill_badge(hint, theme.slate_badge_bg, theme.slate_badge_fg))
    }
    if let Some(err) = &info.model_error {
        signals = signals.child(
            div()
                .text_color(theme.danger)
                .max_w(px(270.))
                .truncate()
                .child(format!("{} · {err}", tr(lang, "推理失败", "Model error"))),
        );
    } else if let Some(pred) = &info.prediction {
        let ename = pred
            .model_name
            .split_once("] ")
            .map(|(backend, _)| backend.trim_start_matches('['));
        let model = preset
            .map(|p| onnx_preset_chip_labels(p, lang).0)
            .unwrap_or_default();
        let engine = ename.map_or_else(
            || pred.model_name.clone(),
            |name| format!("{model} · {name}"),
        );
        signals = signals
            .child(
                div()
                    .text_color(theme.text_muted)
                    .child(format!("{engine} · {} ms", pred.inference_ms)),
            )
            .child(pill_badge(
                format!(
                    "{} {:.1}",
                    score_label(preset, lang),
                    pred.ai_probability * 100.
                ),
                theme.info_soft,
                theme.info,
            ));
    } else if !info.generation_marker {
        signals = signals.child(pill_badge(
            tr(lang, "未检出生成标记", "No marker found"),
            theme.slate_badge_bg,
            theme.slate_badge_fg,
        ));
    }
    signals
}
