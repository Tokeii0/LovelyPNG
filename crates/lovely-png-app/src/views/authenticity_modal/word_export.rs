//! Export the analyzed frame, never the A/B reference, overlay, or held original.
use super::*;
use crate::components::BentoTextInput;
use crate::state::DocumentTab;
use gpui::{AsyncApp, WeakEntity};
use lovely_png_core::answer_report::{
    answer_question_from_report, build_answer_reports, evidence_images_for_report, AnswerQuestion,
    AnswerReportLayout, ReportEvidenceImage,
};
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Default)]
pub(super) struct WordExport {
    pub note: Option<Entity<BentoTextInput>>,
    busy: bool,
    notice: Option<String>,
}

pub(super) struct Exam {
    pub name: String,
    pub report: AuthenticityReport,
    pub image: RgbaImageBuffer,
    pub reference: Option<RgbaImageBuffer>,
    pub modified: bool,
    pub source: String,
}

enum Source {
    Tab { id: u64, revision: u64, render: u64 },
    Batch(batch::WordSource),
}

fn ready(tab: &DocumentTab, key: &str) -> bool {
    let (Some(cache), Some(decoded)) = (&tab.authenticity_cache, &tab.mod_decode) else {
        return false;
    };
    cache.revision == tab.content_revision
        && cache.has_decoded_image
        && !cache.neural_running
        && !cache.ensemble_running
        && !tab
            .ai_detect_cache
            .as_ref()
            .is_some_and(|c| c.neural_running)
        && (cache.neural_config_key.is_empty() || cache.neural_config_key == key)
        && (!tab.is_png() || !tab.needs_render_refresh())
        && (decoded.image.width, decoded.image.height)
            == (cache.report.image_width, cache.report.image_height)
        && (1..=64_000_000)
            .contains(&(u64::from(decoded.image.width) * u64::from(decoded.image.height)))
}

fn tab_exam(store: &AppStore, id: u64, revision: u64, render: u64, lang: Lang) -> Option<Exam> {
    let tab = store.tabs.iter().find(|t| t.id == id)?;
    if tab.content_revision != revision
        || tab.render_revision != render
        || !ready(tab, &store.prefs.ai_neural_config_key())
    {
        return None;
    }
    let image = &tab.mod_decode.as_ref()?.image;
    let reference = tab
        .orig_decode
        .as_ref()
        .filter(|d| &d.image != image)
        .map(|d| make_preview_thumbnail(&d.image, 480));
    let modified = reference.is_some() || tab.dirty || tab.preview_options != Default::default();
    let source = if modified {
        tr(
            lang,
            "当前编辑或预览版本，并非原始文件",
            "Analyzed edit or preview, not the original file",
        )
    } else {
        tr(lang, "已分析的解码图像", "Analyzed decoded image")
    };
    Some(Exam {
        name: tab
            .file_context
            .file_name
            .clone()
            .unwrap_or_else(|| tab.title.clone()),
        report: tab.authenticity_cache.as_ref()?.report.clone(),
        image: image.clone(),
        reference,
        modified,
        source: source.into(),
    })
}

impl Exam {
    fn question(self, number: u32, batch: bool, side: u32, lang: Lang) -> AnswerQuestion {
        let zh = lang == Lang::Zh;
        // Local regions use full-resolution coordinates. Reduce only after rendering.
        let mut evidence = evidence_images_for_report(&self.image, &self.report, zh);
        for item in &mut evidence {
            if item.image.width.max(item.image.height) > side {
                item.image = make_preview_thumbnail(&item.image, side);
            }
        }
        let image = if self.image.width.max(self.image.height) > side {
            make_preview_thumbnail(&self.image, side)
        } else {
            self.image
        };
        // The core captions the first image as an original for comparison only.
        // Never put a modified preview in that slot, even if the original is unavailable.
        let original = if self.modified {
            evidence.insert(
                0,
                ReportEvidenceImage {
                    caption: tr(
                        lang,
                        "当前检验图像（判断和检验图均基于此版本）",
                        "Analyzed version used for the assessment and overlays",
                    )
                    .into(),
                    image,
                },
            );
            self.reference.map(|r| {
                if r.width.max(r.height) > side {
                    make_preview_thumbnail(&r, side)
                } else {
                    r
                }
            })
        } else {
            Some(image)
        };
        let mut question =
            answer_question_from_report(number, self.name, &self.report, original, evidence, zh);
        let label = if batch {
            tr(
                lang,
                "批量初筛（仅供参考）",
                "Batch screening (indicative only)",
            )
        } else {
            tr(lang, "检验图像", "Image examined")
        };
        question.details.push((label.into(), self.source));
        question
    }
}

fn destination(split: bool, lang: Lang) -> Result<Option<PathBuf>, String> {
    // As with the batch picker, use a clean COM apartment for the native dialog.
    let picked = std::thread::spawn(move || {
        let dialog = rfd::FileDialog::new().set_title(tr(
            lang,
            "导出 Word 报告（不覆盖）",
            "Export Word report (no overwrite)",
        ));
        if split {
            dialog.pick_folder()
        } else {
            dialog
                .add_filter("Word", &["docx"])
                .set_file_name("LovelyPNG.docx")
                .save_file()
        }
    })
    .join()
    .map_err(|_| tr(lang, "保存窗口无法打开", "Could not open save dialog"))?;
    let Some(mut path) = picked else {
        return Ok(None);
    };
    if split {
        for n in 1..=1000 {
            let dir = path.join(format!("LovelyPNG-{n}"));
            match std::fs::create_dir(&dir) {
                Ok(()) => return Ok(Some(dir)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.to_string()),
            }
        }
        return Err(tr(lang, "请选择其他文件夹", "Choose another folder").into());
    }
    if path.extension().is_none() {
        path.set_extension("docx");
    }
    if !path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("docx"))
        || path.exists()
    {
        return Err(tr(
            lang,
            "请使用新的 .docx 文件名",
            "Choose a new .docx file name",
        )
        .into());
    }
    Ok(Some(path))
}

fn save(
    path: &Path,
    questions: &[AnswerQuestion],
    layout: AnswerReportLayout,
    lang: Lang,
) -> Result<(), String> {
    let docs = build_answer_reports(questions, layout, "LovelyPNG", lang == Lang::Zh)
        .map_err(|e| e.to_string())?;
    for (name, bytes) in docs {
        let path = if layout == AnswerReportLayout::SingleFile {
            path.to_owned()
        } else {
            path.join(name)
        };
        std::fs::File::create_new(&path)
            .and_then(|mut file| file.write_all(&bytes))
            .map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(())
}

async fn export(
    view: WeakEntity<AuthenticityModalView>,
    cx: &mut AsyncApp,
    sources: Vec<Source>,
    layout: AnswerReportLayout,
    lang: Lang,
    note: String,
) -> Result<Option<String>, String> {
    let split = layout == AnswerReportLayout::OneFilePerQuestion;
    let Some(path) = cx
        .background_executor()
        .spawn(async move { destination(split, lang) })
        .await?
    else {
        return Ok(None);
    };
    let total = sources.len();
    // The merged API needs all questions together. Budget ~100 MiB for five RGBA
    // previews per question. Split exports retain just one question at a time.
    let side = if split {
        1600
    } else {
        (5_000_000. / total as f64).sqrt().min(1600.) as u32
    };
    let mut merged = Vec::new();
    for (index, source) in sources.into_iter().enumerate() {
        let number = index as u32 + 1;
        let batch = matches!(source, Source::Batch(_));
        let exam = match source {
            Source::Tab {
                id,
                revision,
                render,
            } => view
                .update(cx, |view, cx| {
                    tab_exam(view.store.read(cx), id, revision, render, lang)
                })
                .map_err(|e| e.to_string())?
                .ok_or_else(|| {
                    tr(lang, "标签已变更，请重试", "Tab changed; retry export").to_string()
                })?,
            Source::Batch(row) => {
                cx.background_executor()
                    .spawn(async move {
                        let name = row.name.clone();
                        row.load(lang).map_err(|e| format!("{name}: {e}"))
                    })
                    .await?
            }
        };
        let target = path.clone();
        let note = note.clone();
        let question = cx
            .background_executor()
            .spawn(async move {
                let mut q = exam.question(number, batch, side, lang);
                if !note.is_empty() {
                    q.details
                        .push((tr(lang, "人工备注", "Reviewer note").into(), note));
                }
                if split {
                    save(&target, &[q], layout, lang)?;
                    Ok::<_, String>(None)
                } else {
                    Ok(Some(q))
                }
            })
            .await?;
        merged.extend(question);
    }
    if !split {
        let target = path.clone();
        cx.background_executor()
            .spawn(async move { save(&target, &merged, layout, lang) })
            .await?;
    }
    Ok(Some(format!(
        "{} ({total}) · {}",
        tr(lang, "已导出 Word", "Word exported"),
        path.display()
    )))
}

impl AuthenticityModalView {
    fn start_word(
        &mut self,
        batch: bool,
        current: bool,
        layout: AnswerReportLayout,
        cx: &mut Context<Self>,
    ) {
        if self.word.busy {
            return;
        }
        let store = self.store.read(cx);
        let lang = store.prefs.lang;
        let key = store.prefs.ai_neural_config_key();
        let sources: Vec<_> = if batch && self.batch.word_count() > 0 {
            self.batch
                .word_sources()
                .into_iter()
                .map(Source::Batch)
                .collect()
        } else if !batch {
            store
                .tabs
                .iter()
                .enumerate()
                .filter(|(i, tab)| (!current || Some(*i) == store.active_tab) && ready(tab, &key))
                .map(|(_, t)| Source::Tab {
                    id: t.id,
                    revision: t.content_revision,
                    render: t.render_revision,
                })
                .collect()
        } else {
            Vec::new()
        };
        if sources.is_empty() {
            self.word.notice = Some(
                tr(
                    lang,
                    "暂无可导出的结果，请完成分析或重新检测。",
                    "No current results. Finish analysis or rerun detection.",
                )
                .into(),
            );
            cx.notify();
            return;
        }
        let note = self
            .word
            .note
            .as_ref()
            .map(|n| n.read(cx).value().trim())
            .unwrap_or_default();
        if note.chars().count() > 1000 {
            self.word.notice = Some(
                tr(
                    lang,
                    "人工备注限 1000 字",
                    "Limit the reviewer note to 1,000 characters",
                )
                .into(),
            );
            cx.notify();
            return;
        }
        let note = note.to_owned();
        self.word.busy = true;
        self.word.notice = None;
        cx.spawn(async move |this, cx| {
            let result = export(this.clone(), cx, sources, layout, lang, note).await;
            let _ = this.update(cx, |view, cx| {
                view.word.busy = false;
                view.word.notice = result.unwrap_or_else(|e| {
                    Some(format!(
                        "{}: {e}",
                        tr(lang, "Word 导出未完成", "Word export incomplete")
                    ))
                });
                cx.notify();
            });
        })
        .detach();
        cx.notify();
    }

    pub(super) fn render_word_export(
        &mut self,
        batch: bool,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let store = self.store.read(cx);
        let (title, count) = if batch {
            (
                tr(lang, "Word · 批量初筛", "Word · Batch"),
                self.batch.word_count(),
            )
        } else {
            let key = store.prefs.ai_neural_config_key();
            (
                tr(lang, "Word · 已分析标签", "Word · Analyzed tabs"),
                store.tabs.iter().filter(|t| ready(t, &key)).count(),
            )
        };
        let mut row = div()
            .flex()
            .items_center()
            .flex_wrap()
            .gap(px(6.))
            .child(format!("{title} ({count})"));
        if self.word.busy {
            row = row.child(tr(lang, "正在导出…", "Exporting…"));
        } else {
            for (id, label, current, layout) in [
                (
                    "word-current",
                    tr(lang, "当前题", "Current"),
                    true,
                    AnswerReportLayout::SingleFile,
                ),
                (
                    "word-all",
                    tr(lang, "全部合并", "Merge all"),
                    false,
                    AnswerReportLayout::SingleFile,
                ),
                (
                    "word-split",
                    tr(lang, "一题一份", "One per image"),
                    false,
                    AnswerReportLayout::OneFilePerQuestion,
                ),
            ] {
                if batch && current {
                    continue;
                }
                row = row.child(
                    compact_button_with_icon(
                        id,
                        IconName::Download,
                        label,
                        ButtonVariant::Secondary,
                        false,
                        theme,
                    )
                    .on_click(cx.listener(move |view, _, _, cx| {
                        view.start_word(batch, current, layout, cx)
                    })),
                );
            }
            let note = self.word.note.get_or_insert_with(|| {
                cx.new(|cx| {
                    BentoTextInput::new(cx)
                        .with_theme(*theme)
                        .with_placeholder(tr(
                            lang,
                            "可选备注（用于每题）",
                            "Optional note for each image",
                        ))
                })
            });
            row = row.child(div().flex_1().min_w(px(190.)).child(note.clone()));
        }
        div()
            .flex()
            .flex_col()
            .gap(px(4.))
            .mb(px(10.))
            .text_xs()
            .text_color(theme.text_secondary)
            .child(row)
            .children(self.word.notice.clone())
    }
}
