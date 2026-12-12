//! Non-modal, opt-in code reader. Only finder detection runs without a click.
use super::*;
use crate::components::{compact_button, icon_only_button, ButtonVariant};
use crate::state::DocumentTab;
use gpui::{ClipboardItem, Div};
use lovely_png_core::barcode::{
    has_code_candidate, repair_qr_finder_patterns, scan_barcodes_safe, BarcodeScanLevel,
    DecodedBarcode, QrRepairMode,
};
use lovely_png_core::{
    apng, encode_rgba_to_png_bytes, ChannelView, ChunkType, NativeSampleBuffer, PngDocument,
};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Source {
    Image,
    Before(Option<usize>),
    Overlay(CanvasOverlayMode),
}

// Overlay changes do not necessarily bump render_revision. Pan, zoom, theme and
// language changes, on the other hand, must not restart a scan.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ViewKey {
    tab: u64,
    revision: u64,
    source: Source,
    frame: usize,
}

impl ViewKey {
    fn for_tab(tab: &DocumentTab) -> Self {
        let source = if tab.hold_original || tab.compare_mode == CompareMode::HoldOriginal {
            Source::Before(
                tab.compare_external
                    .as_ref()
                    .map(|(_, _, image)| image.id.0),
            )
        } else {
            match tab.overlay_mode {
                CanvasOverlayMode::Normal
                | CanvasOverlayMode::Channel(ChannelView::Rgba)
                | CanvasOverlayMode::AiVisual(_) => Source::Image,
                _ if tab.forensic_overlay.is_active() => Source::Image,
                mode => Source::Overlay(mode),
            }
        };
        Self {
            tab: tab.id,
            revision: tab.render_revision,
            source,
            frame: tab.apng_frame_index,
        }
    }

    fn current(store: &AppStore) -> Option<Self> {
        store.active_tab().map(Self::for_tab)
    }

    fn label(self, lang: Lang) -> &'static str {
        match self.source {
            Source::Before(_) => tr(lang, "对比原图", "Before image"),
            Source::Overlay(
                CanvasOverlayMode::BitPlane { .. } | CanvasOverlayMode::LsbHighlight,
            ) => tr(lang, "当前位平面", "Current bit plane"),
            Source::Overlay(_) => tr(lang, "当前叠加图", "Current overlay"),
            Source::Image => tr(lang, "当前图像", "Current image"),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Action {
    Quick,
    Deep,
    Repair,
}

struct Report {
    hits: Vec<DecodedBarcode>,
    repair: Option<(QrRepairMode, Vec<u8>)>,
}

enum Status {
    Running(Action),
    Done(Action, Report),
    Failed,
}

#[derive(Default)]
pub(super) struct CodeScanner {
    active: Option<ViewKey>,
    probe: Option<Task<()>>,
    // False includes both a negative probe and an explicitly dismissed prompt.
    candidates: HashMap<ViewKey, bool>,
    panel: Option<ViewKey>,
    reports: HashMap<u64, (ViewKey, Status)>,
}

// Share the canvas texture, not a UI-thread copy of an entire RGBA buffer.
// CanvasView has already rendered native-depth bit planes into overlay_img.
enum Pixels {
    Texture(Arc<RenderImage>),
    Frame(PngDocument, PreviewOptions, usize),
}

struct Input {
    pixels: Pixels,
    native: Option<NativeSampleBuffer>,
}

impl Input {
    fn capture(store: &AppStore, key: ViewKey, deep: bool) -> Option<Self> {
        let tab = store.active_tab()?;
        if ViewKey::for_tab(tab) != key || tab.needs_render_refresh() {
            return None;
        }
        // Deep scans inspect the underlying channels, not the flattened overlay.
        let (image, decoded) = match key.source {
            Source::Before(Some(_)) => (&tab.compare_external.as_ref()?.2, None),
            Source::Before(None) => (tab.orig_img.as_ref()?, tab.orig_decode.as_ref()),
            Source::Overlay(_) if !deep => (tab.overlay_img.as_ref()?, None),
            _ if tab.doc.first_chunk(ChunkType::ACTL).is_some() => {
                // Ordinary APNG frames are private to CanvasView. Rebuild only
                // the paused view off-thread, never scan on playback ticks.
                return Some(Self {
                    pixels: Pixels::Frame(tab.doc.clone(), tab.preview_options.clone(), key.frame),
                    native: None,
                });
            }
            _ => (tab.mod_img.as_ref()?, tab.mod_decode.as_ref()),
        };
        let native = decoded
            .and_then(|d| d.native_samples.as_ref())
            .filter(|n| deep && (n.bit_depth == 16 || n.bit_depth < 8))
            .cloned();
        Some(Self {
            pixels: Pixels::Texture(image.clone()),
            native,
        })
    }

    fn rgba(self) -> Option<RgbaImageBuffer> {
        match self.pixels {
            Pixels::Texture(image) => {
                let mut bytes = image.as_bytes(0)?.to_vec();
                let size = image.size(0);
                // Inverse of rgba_to_render_image's BGRA upload.
                for pixel in bytes.chunks_exact_mut(4) {
                    pixel.swap(0, 2);
                }
                RgbaImageBuffer::from_raw(size.width.into(), size.height.into(), bytes).ok()
            }
            Pixels::Frame(doc, options, index) => {
                apng::decode_apng_frames_with_options(&doc, &options)
                    .ok()?
                    .into_iter()
                    .nth(index)
                    .map(|frame| frame.image)
            }
        }
    }

    fn scan(mut self, action: Action) -> Option<Report> {
        let native = self.native.take();
        let image = self.rgba()?;
        if action == Action::Repair {
            let Some(repaired) = repair_qr_finder_patterns(&image) else {
                return Some(Report {
                    hits: vec![],
                    repair: None,
                });
            };
            let png = encode_rgba_to_png_bytes(&repaired.image).ok()?;
            return Some(Report {
                hits: repaired.decoded,
                repair: Some((repaired.mode, png)),
            });
        }
        let level = if action == Action::Deep {
            BarcodeScanLevel::Deep
        } else {
            BarcodeScanLevel::Quick
        };
        let hits = scan_barcodes_safe(&image, native.as_ref(), level).ok()?;
        Some(Report { hits, repair: None })
    }
}

impl LovelyPngApp {
    fn sync_code_probe(&mut self, cx: &mut Context<Self>) {
        let store = self.store.read(cx);
        let active = store
            .active_tab()
            .filter(|tab| !store.show_welcome_overlay && !tab.apng_playing)
            .map(ViewKey::for_tab);
        if self.codes.active == active {
            return;
        }
        self.codes.active = active;
        self.codes.panel = None;
        self.codes.probe = None;
        self.codes.candidates.retain(|key, _| {
            store
                .tabs
                .iter()
                .any(|t| t.id == key.tab && t.render_revision == key.revision)
        });
        self.codes.reports.retain(|id, (key, status)| {
            store.tabs.iter().any(|t| {
                t.id == *id
                    && (matches!(status, Status::Running(_)) || t.render_revision == key.revision)
            })
        });
        let Some(key) = active else { return };
        if self.codes.candidates.contains_key(&key) {
            return;
        }

        // The shell renders before its canvas child. Wait for textures to be
        // refreshed, and coalesce rapid plane selection / tab changes.
        self.codes.probe = Some(cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(Duration::from_millis(240))
                .await;
            let input = this
                .update(cx, |app, cx| {
                    let store = app.store.read(cx);
                    if store.active_tab()?.apng_playing || app.codes.candidates.contains_key(&key) {
                        return None;
                    }
                    Input::capture(store, key, false)
                })
                .ok()
                .flatten();
            let Some(input) = input else { return };
            let found = cx
                .background_executor()
                .spawn(async move { input.rgba().is_some_and(|img| has_code_candidate(&img)) })
                .await;
            let _ = this.update(cx, |app, cx| {
                if app.codes.active == Some(key) && !app.codes.candidates.contains_key(&key) {
                    app.codes.candidates.insert(key, found);
                    if found {
                        cx.notify();
                    }
                }
            });
        }));
    }

    pub(crate) fn open_codes(&mut self, cx: &mut Context<Self>) {
        let Some(key) = ViewKey::current(self.store.read(cx)) else {
            return;
        };
        if self.codes.panel == Some(key) {
            self.dismiss_codes(cx);
            return;
        }
        if self
            .store
            .read(cx)
            .active_tab()
            .is_some_and(|t| t.apng_playing)
        {
            self.store.update(cx, |s, cx| {
                if let Some(tab) = s.active_tab_mut() {
                    tab.apng_playing = false;
                }
                cx.notify();
            });
        }
        self.sync_code_probe(cx);
        if self
            .codes
            .reports
            .get(&key.tab)
            .is_some_and(|(k, _)| *k == key)
        {
            self.codes.panel = Some(key);
            cx.notify();
        } else {
            self.scan_codes(key, Action::Quick, cx);
        }
    }

    pub(super) fn dismiss_codes(&mut self, cx: &mut Context<Self>) -> bool {
        let Some(key) = self.codes.active else {
            return false;
        };
        if self.codes.panel.take().is_none() && self.codes.candidates.get(&key) != Some(&true) {
            return false;
        }
        self.codes.candidates.insert(key, false);
        cx.notify();
        true
    }

    fn scan_codes(&mut self, key: ViewKey, action: Action, cx: &mut Context<Self>) {
        if ViewKey::current(self.store.read(cx)) != Some(key) {
            return;
        }
        self.codes.probe = None;
        self.codes.candidates.insert(key, false);
        self.codes.panel = Some(key);
        cx.notify();
        // A dismissed scan may still be running. Do not stack CPU-heavy jobs.
        if matches!(
            self.codes.reports.get(&key.tab),
            Some((_, Status::Running(_)))
        ) {
            return;
        }
        let Some(input) = Input::capture(self.store.read(cx), key, action == Action::Deep) else {
            self.codes.reports.insert(key.tab, (key, Status::Failed));
            return;
        };
        self.codes
            .reports
            .insert(key.tab, (key, Status::Running(action)));
        cx.spawn(async move |this, cx| {
            let result = cx
                .background_executor()
                .spawn(async move {
                    std::panic::catch_unwind(|| input.scan(action))
                        .ok()
                        .flatten()
                })
                .await;
            let _ = this.update(cx, |app, cx| {
                let Some((owner, status)) = app.codes.reports.get_mut(&key.tab) else {
                    return;
                };
                if *owner != key {
                    return;
                }
                if app
                    .store
                    .read(cx)
                    .tabs
                    .iter()
                    .any(|t| ViewKey::for_tab(t) == key)
                {
                    *status = result.map_or(Status::Failed, |report| Status::Done(action, report));
                } else {
                    app.codes.reports.remove(&key.tab);
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub(super) fn render_codes(
        &mut self,
        theme: &ThemeColors,
        lang: Lang,
        height: f32,
        cx: &mut Context<Self>,
    ) -> Option<Div> {
        self.sync_code_probe(cx);
        let key = self.codes.active?;
        let tab = self.store.read(cx).active_tab()?;
        if tab.apng_playing || tab.hover_preview.is_active() {
            return None;
        }
        let expanded = self.codes.panel == Some(key);
        if !expanded && self.codes.candidates.get(&key) != Some(&true) {
            return None;
        }
        let close = icon_only_button(
            "codes-close",
            IconName::X,
            14.,
            ButtonVariant::Ghost,
            false,
            theme,
        )
        .on_click(cx.listener(|app, _, _, cx| {
            app.dismiss_codes(cx);
        }));
        let mut header = div()
            .flex()
            .items_center()
            .gap(px(8.))
            .child(icon(IconName::Scan, 17., theme.accent))
            .child(div().flex_1().font(ui_font_semibold()).child(if expanded {
                tr(lang, "二维码与条形码", "QR & barcodes")
            } else {
                tr(lang, "发现疑似二维码", "Possible 2D code")
            }));
        let mut card = div()
            .occlude()
            .flex()
            .flex_col()
            .gap(px(9.))
            .p(px(12.))
            .rounded(px(RADIUS_CARD))
            .bg(theme.card_bg)
            .border_1()
            .border_color(theme.border)
            .shadow(theme.floating_shadow())
            .text_xs()
            .text_color(theme.text_primary);
        if !expanded {
            header = header.child(
                compact_button(
                    "codes-decode",
                    tr(lang, "识别", "Decode"),
                    ButtonVariant::Primary,
                    false,
                    theme,
                )
                .on_click(cx.listener(move |app, _, _, cx| app.scan_codes(key, Action::Quick, cx))),
            );
            card = card.w(px(292.)).child(header.child(close));
        } else {
            let current = self.codes.reports.get(&key.tab);
            let busy = matches!(current, Some((_, Status::Running(_))));
            let mut actions = div().flex().items_center().gap(px(6.));
            for (id, action, label) in [
                (
                    "codes-quick",
                    Action::Quick,
                    tr(lang, "快速识别", "Quick scan"),
                ),
                (
                    "codes-deep",
                    Action::Deep,
                    tr(lang, "深度扫描 (LSB)", "Deep scan (LSB)"),
                ),
                (
                    "codes-repair",
                    Action::Repair,
                    tr(lang, "修复二维码", "Repair QR"),
                ),
            ] {
                let button = compact_button(id, label, ButtonVariant::SoftAccent, false, theme);
                actions = actions.child(if busy {
                    button.opacity(0.5).cursor_not_allowed()
                } else {
                    button
                        .on_click(cx.listener(move |app, _, _, cx| app.scan_codes(key, action, cx)))
                });
            }
            let mut body = div()
                .id("codes-results")
                .flex()
                .flex_col()
                .gap(px(8.))
                .max_h(px((height - 260.).clamp(88., 410.)))
                .overflow_y_scroll()
                .text_color(theme.text_secondary);
            let status = current
                .filter(|(owner, _)| *owner == key)
                .map(|(_, status)| status);
            match status {
                Some(Status::Running(action)) => {
                    body = body.child(match action {
                        Action::Quick => tr(lang, "正在识别…", "Scanning…"),
                        Action::Deep => tr(
                            lang,
                            "正在扫描图像通道与位平面…",
                            "Scanning image channels and bit planes…",
                        ),
                        Action::Repair => tr(
                            lang,
                            "正在重建二维码定位符…",
                            "Rebuilding QR finder patterns…",
                        ),
                    })
                }
                Some(Status::Failed) => {
                    body = body.child(tr(
                        lang,
                        "无法读取图像，请重试。",
                        "Could not scan this image. Try again.",
                    ))
                }
                None if busy => {
                    body = body.child(tr(
                        lang,
                        "正在完成上一次扫描…",
                        "Finishing the previous scan…",
                    ))
                }
                None => {
                    body = body.child(tr(
                        lang,
                        "视图已更改，请重新扫描。",
                        "View changed. Scan again.",
                    ))
                }
                Some(Status::Done(action, report)) => {
                    if let Some((mode, _)) = &report.repair {
                        body = body
                            .child(tr(lang, mode.label_zh(), mode.label_en()))
                            .child(
                                compact_button(
                                    "codes-open-repair",
                                    tr(lang, "在新标签页查看修复图", "View repair in new tab"),
                                    ButtonVariant::Secondary,
                                    false,
                                    theme,
                                )
                                .on_click(
                                    cx.listener(move |app, _, _, cx| app.open_code_repair(key, cx)),
                                ),
                            );
                    }
                    if report.hits.is_empty() {
                        body = body.child(match action {
                            Action::Quick => tr(
                                lang,
                                "未能识别。可尝试深度扫描，或修复缺失的二维码定位符。",
                                "No code decoded. Try a deep scan or repair missing QR corners.",
                            ),
                            Action::Deep => tr(
                                lang,
                                "深度扫描未能识别出码。",
                                "No codes decoded by deep scan.",
                            ),
                            Action::Repair => tr(
                                lang,
                                "未能恢复可识别的二维码。",
                                "Could not recover a readable QR code.",
                            ),
                        });
                    }
                    for (index, hit) in report.hits.iter().enumerate() {
                        let (kind, source) = match lang {
                            Lang::Zh => (hit.payload_kind.label_zh(), hit.source.label_zh()),
                            Lang::En => (hit.payload_kind.label_en(), hit.source.label_en()),
                        };
                        let text = hit.text.clone();
                        let copy = compact_button(
                            ("codes-copy", index),
                            tr(lang, "复制", "Copy"),
                            ButtonVariant::Secondary,
                            false,
                            theme,
                        )
                        .on_click(cx.listener(move |app, _, _, cx| {
                            if ViewKey::current(app.store.read(cx)) != Some(key) {
                                return;
                            }
                            cx.write_to_clipboard(ClipboardItem::new_string(text.clone()));
                            app.store.update(cx, |s, cx| {
                                s.prefs.show_toast(
                                    ToastLevel::Success,
                                    tr(lang, "已复制识别结果", "Code text copied"),
                                );
                                cx.notify();
                            });
                        }));
                        body =
                            body.child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .flex_shrink_0()
                                    .gap(px(5.))
                                    .p(px(8.))
                                    .rounded(px(8.))
                                    .bg(theme.subcard_bg)
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(6.))
                                            .child(div().flex_1().child(format!(
                                                "{} · {kind} · {source}",
                                                hit.format
                                            )))
                                            .child(copy),
                                    )
                                    .child(
                                        div()
                                            .font(mono_font())
                                            .text_color(theme.text_primary)
                                            .child(hit.text.clone()),
                                    ),
                            );
                    }
                }
            }
            card = card
                .w(px(384.))
                .child(header.child(close))
                .child(actions)
                .child(div().text_color(theme.text_muted).child(format!(
                    "{} · {}",
                    key.label(lang),
                    tr(
                        lang,
                        "深度扫描检查底图，链接不会自动打开。",
                        "Deep scan uses base pixels. Links stay closed."
                    )
                )))
                .child(body);
        }
        Some(div().absolute().right(px(16.)).top(px(58.)).child(card))
    }

    fn open_code_repair(&mut self, key: ViewKey, cx: &mut Context<Self>) {
        if ViewKey::current(self.store.read(cx)) != Some(key) {
            return;
        }
        let Some((owner, Status::Done(_, report))) = self.codes.reports.get(&key.tab) else {
            return;
        };
        if *owner != key {
            return;
        }
        if let Some((_, png)) = &report.repair {
            self.store.update(cx, |s, cx| {
                let lang = s.prefs.lang;
                if s.open_extracted_png(tr(lang, "修复二维码.png", "Repaired QR.png"), png)
                    .is_err()
                {
                    s.prefs.show_toast(
                        ToastLevel::Error,
                        tr(lang, "无法打开修复图", "Could not open repaired image"),
                    );
                }
                cx.notify();
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_follows_view_and_rejects_stale_keys() {
        let mut store = AppStore::new();
        store.open_document("one", None, false, PngDocument::new_empty());
        let base = RgbaImageBuffer::from_raw(1, 1, vec![12, 34, 56, 78]).unwrap();
        let plane = RgbaImageBuffer::from_raw(1, 1, vec![255; 4]).unwrap();
        let tab = store.active_tab_mut().unwrap();
        tab.mod_img = Some(rgba_to_render_image(&base));
        tab.overlay_img = Some(rgba_to_render_image(&plane));
        tab.cached_render_revision = tab.render_revision;
        let before = ViewKey::for_tab(tab);
        tab.zoom = 2.0;
        assert!(before == ViewKey::for_tab(tab));
        tab.overlay_mode = CanvasOverlayMode::BitPlane { channel: 1, bit: 0 };
        let key = ViewKey::for_tab(tab);
        assert!(Input::capture(&store, before, false).is_none());
        assert_eq!(
            Input::capture(&store, key, false).unwrap().rgba(),
            Some(plane)
        );
        assert_eq!(
            Input::capture(&store, key, true).unwrap().rgba(),
            Some(base)
        );
        store.open_document("two", None, false, PngDocument::new_empty());
        assert!(Input::capture(&store, key, false).is_none());
        store.select_tab(0);
        assert!(ViewKey::current(&store) == Some(key));
        store.active_tab_mut().unwrap().mark_dirty_render();
        assert!(Input::capture(&store, key, false).is_none());
        assert!(Input::capture(&store, ViewKey::current(&store).unwrap(), false).is_none());
    }
}
