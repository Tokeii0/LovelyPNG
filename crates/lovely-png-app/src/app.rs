mod codes;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use gpui::prelude::*;
use gpui::{
    Animation, AnimationExt as _, AnyView, App, Context, DragMoveEvent, ElementId, Entity,
    ExternalPaths, FocusHandle, Hsla, KeyDownEvent, Render, RenderImage, ScrollHandle,
    SharedString, Task, Window, div, ease_out_quint, px,
};
use lovely_png_core::metadata::scan_privacy_report;
use lovely_png_core::{
    AiVerdict, AuthenticityVerdict, EditSafetyMode, FileContextHint, ImageSourceFormat,
    PNG_SIGNATURE, PreviewOptions, RgbaImageBuffer, ValidationSeverity, auto_repair_png,
    decode_document, diagnose_png_repair, export_authenticity_report_html,
    export_authenticity_report_json, generate_sample_png, list_sample_presets, render_ela_overlay,
    repair_raw_file_bytes, validate_document,
};

use crate::components::{
    IconName, ToastLevel, icon, is_any_text_input_focused, make_preview_thumbnail, render_toast,
    rgba_to_render_image,
};
use crate::i18n::{Lang, format_bytes, tr};
use crate::onnx_ai::{self, AiModelPreset, DownloadStage};
use crate::state::{
    AiModelDownloadState, AppStore, CanvasOverlayMode, CompareMode, ExpertInspectorTab,
    PendingAppAction, ToolRailTab, UpdateState, WorkspaceMode, detect_image_format,
    file_context_from_path, raw_ensemble_to_core_report,
};
use crate::theme::{
    RADIUS_CARD, RADIUS_PILL, ThemeColors, ThemeMode, mono_font, ui_font, ui_font_medium,
    ui_font_semibold,
};
use crate::updater::{self, SelfUpdateAction, UpdateCheckOutcome};
use crate::views::canvas::CanvasView;
use crate::views::easy_mode::EasyModeView;
use crate::views::expert_mode::ExpertInspectorView;
use crate::views::settings_modal::render_settings_modal;
use crate::views::topbar::render_topbar;
use crate::views::welcome::render_welcome_view;
use crate::views::{
    AuthenticityModalView, ChunkEditorModalView, ScanlineModalView, SimilarityModalView,
};

/// Localized native window title matching the active UI language.
pub fn localized_window_title(lang: Lang) -> &'static str {
    match lang {
        Lang::Zh => "LovelyPNG — 现代可视化 PNG 工坊",
        Lang::En => "LovelyPNG — Modern Visual PNG Studio",
    }
}

/// Startup configuration parsed from CLI flags and positional file arguments.
#[derive(Debug, Default, Clone)]
pub struct StartupOptions {
    pub files: Vec<PathBuf>,
    pub samples: Vec<String>,
    pub mode: Option<WorkspaceMode>,
    pub theme: Option<ThemeMode>,
    pub lang: Option<Lang>,
    pub inspector_tab: Option<ExpertInspectorTab>,
    pub compare_mode: Option<CompareMode>,
    pub overlay_mode: Option<CanvasOverlayMode>,
    pub auto_repair: bool,
}

/// Lightweight cached health & privacy indicators for an open PNG tab.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct TabHealthStatus {
    pub is_damaged: bool,
    pub has_privacy: bool,
}

/// Calm floating tooltip rendered via GPUI's native overlay layer for icon rail & titlebar buttons.
struct StudioTooltip {
    text: SharedString,
    shortcut: Option<SharedString>,
    bg: Hsla,
    fg: Hsla,
    border: Hsla,
    shadow_color: Hsla,
}

impl Render for StudioTooltip {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        let shadow = vec![gpui::BoxShadow {
            color: self.shadow_color,
            offset: gpui::point(px(0.0), px(4.0)),
            blur_radius: px(12.0),
            spread_radius: px(-2.0),
        }];
        div()
            .flex()
            .items_center()
            .gap(px(6.0))
            .px(px(9.0))
            .py(px(5.0))
            .rounded(px(7.0))
            .bg(self.bg)
            .border_1()
            .border_color(self.border)
            .shadow(shadow)
            .text_color(self.fg)
            .font(ui_font_medium())
            .text_size(px(11.5))
            .line_height(px(15.0))
            .whitespace_nowrap()
            .child(self.text.clone())
            .when_some(self.shortcut.clone(), |el, sc| {
                el.child(
                    div()
                        .font(mono_font())
                        .text_size(px(10.5))
                        .opacity(0.72)
                        .child(sc),
                )
            })
    }
}

/// Builds a crisp native GPUI tooltip matching the active studio theme.
pub(crate) fn build_studio_tooltip(
    text: impl Into<SharedString>,
    shortcut: Option<&'static str>,
    theme: &ThemeColors,
    cx: &mut App,
) -> AnyView {
    let text = text.into();
    let shortcut = shortcut.map(SharedString::from);
    let bg = theme.tooltip_bg;
    let fg = theme.tooltip_fg;
    let border = if theme.is_dark {
        theme.border_strong.opacity(0.35)
    } else {
        theme.tooltip_bg
    };
    let shadow_color = theme.floating_shadow_color;
    cx.new(move |_| StudioTooltip {
        text,
        shortcut,
        bg,
        fg,
        border,
        shadow_color,
    })
    .into()
}

/// Root GPUI desktop shell for LovelyPNG's V2 Icon Rail Workbench:
/// owns `Entity<AppStore>`, single-focus drawers (`EasyModeView` & `ExpertInspectorView`),
/// massive calm `CanvasView`, sample thumbnails, OS drag-and-drop handling, keyboard shortcuts,
/// and smooth theme/toast timers.
pub struct LovelyPngApp {
    pub store: Entity<AppStore>,
    pub canvas: Entity<CanvasView>,
    pub easy_mode: Entity<EasyModeView>,
    pub expert_inspector: Entity<ExpertInspectorView>,
    pub chunk_editor_modal: Entity<ChunkEditorModalView>,
    pub scanline_modal: Entity<ScanlineModalView>,
    pub similarity_modal: Entity<SimilarityModalView>,
    pub authenticity_modal: Entity<AuthenticityModalView>,
    pub focus_handle: FocusHandle,
    pub(crate) logo_img: Arc<RenderImage>,
    pub sample_thumbs: Vec<(String, Arc<RenderImage>)>,
    pub is_dragging_external: bool,
    pub tab_scroll_handle: ScrollHandle,
    pub welcome_scroll_handle: ScrollHandle,
    pub settings_scroll_handle: ScrollHandle,
    tab_health_cache: HashMap<u64, (u64, TabHealthStatus)>,
    codes: codes::CodeScanner,
    _theme_task: Option<Task<()>>,
    _toast_task: Option<Task<()>>,
    _update_check_task: Option<Task<()>>,
    _update_download_task: Option<Task<()>>,
    _auto_update_task: Option<Task<()>>,
    _onnx_download_task: Option<Task<()>>,
    last_toast_id: Option<u64>,
    last_workspace_mode: WorkspaceMode,
    last_active_tab_id: Option<u64>,
    last_show_welcome: bool,
    last_rail_tab: ToolRailTab,
    last_drawer_open: bool,
    last_chunk_editor_open: bool,
    last_scanline_modal_open: bool,
    last_similarity_modal_open: bool,
    last_authenticity_modal_open: bool,
}

impl LovelyPngApp {
    pub fn new(options: StartupOptions, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let store = cx.new(|_| AppStore::new());

        // Hydrate persisted user preferences first, then let explicit CLI flags override them.
        store.update(cx, |s, _| {
            s.load_persisted_prefs();

            if let Some(theme) = options.theme {
                s.prefs.set_theme_mode(theme, true);
            }
            if let Some(lang) = options.lang {
                s.prefs.lang = lang;
            }
            if let Some(mode) = options.mode {
                s.set_workspace_mode(mode);
            }

            let lang = s.prefs.lang;

            for sample_id in &options.samples {
                if let Err(err) = s.open_sample(sample_id) {
                    let msg = match lang {
                        Lang::Zh => format!("无法加载示例 `{sample_id}`：{err}"),
                        Lang::En => format!("Failed to load sample `{sample_id}`: {err}"),
                    };
                    s.prefs.show_toast(ToastLevel::Warning, msg);
                }
            }

            for path in &options.files {
                match std::fs::read(path) {
                    Ok(bytes) => {
                        let title = path
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("image.png")
                            .to_string();
                        match open_bytes_with_raw_rescue(
                            s,
                            title.clone(),
                            Some(path.clone()),
                            &bytes,
                        ) {
                            Ok(OpenBytesOutcome::Opened) => {}
                            Ok(OpenBytesOutcome::RescuedByRawRepair(action_count)) => {
                                let msg = match lang {
                                    Lang::Zh => format!(
                                        "`{title}` 原始字节严重受损，已通过字节重同步抢救打开（{action_count} 项恢复）"
                                    ),
                                    Lang::En => format!(
                                        "Rescued severely damaged `{title}` via raw byte recovery ({action_count} fix(es))"
                                    ),
                                };
                                s.prefs.show_toast(ToastLevel::Success, msg);
                            }
                            Err(err) => {
                                let msg = match lang {
                                    Lang::Zh => format!("无法解析 `{title}`：{err}"),
                                    Lang::En => format!("Failed to parse `{title}`: {err}"),
                                };
                                s.prefs.show_toast(ToastLevel::Error, msg);
                            }
                        }
                    }
                    Err(err) => {
                        let name = path.display();
                        let msg = match lang {
                            Lang::Zh => format!("无法读取文件 `{name}`：{err}"),
                            Lang::En => format!("Failed to read `{name}`: {err}"),
                        };
                        s.prefs.show_toast(ToastLevel::Error, msg);
                    }
                }
            }

            if options.auto_repair {
                let mut repaired_summary: Option<String> = None;
                let mut last_repair_err: Option<String> = None;
                let mut repaired_count = 0usize;

                for tab in &mut s.tabs {
                    if !tab.is_png() {
                        continue;
                    }
                    let before_dims = tab.doc.parse_ihdr().map(|i| (i.width, i.height));
                    match auto_repair_png(tab.raw_source_bytes.as_deref(), &tab.doc) {
                        Ok(result) => {
                            if result.repaired_doc != tab.doc {
                                let action_count = result.actions.len();
                                let label = tr(lang, "一键智能修复", "Auto Repair PNG");
                                tab.push_edit(label, result.repaired_doc);
                                tab.reset_view();
                                let after_dims = tab.doc.parse_ihdr().map(|i| (i.width, i.height));
                                if before_dims != after_dims {
                                    tab.compare_mode = CompareMode::SingleModified;
                                }
                                repaired_count += 1;
                                repaired_summary = Some(match (before_dims, after_dims) {
                                    (Some((bw, bh)), Some((aw, ah))) if (bw, bh) != (aw, ah) => {
                                        match lang {
                                            Lang::Zh => format!(
                                                "已自动修复：{bw}×{bh} → {aw}×{ah}（共 {action_count} 项修复）"
                                            ),
                                            Lang::En => format!(
                                                "Auto-repaired: {bw}×{bh} → {aw}×{ah} ({action_count} fix(es))"
                                            ),
                                        }
                                    }
                                    _ => match lang {
                                        Lang::Zh => {
                                            format!("已自动修复 PNG（共 {action_count} 项修复）")
                                        }
                                        Lang::En => {
                                            format!("Auto-repaired PNG ({action_count} fix(es))")
                                        }
                                    },
                                });
                            }
                        }
                        Err(err) => {
                            last_repair_err = Some(match lang {
                                Lang::Zh => format!("自动修复 `{}` 失败：{err}", tab.title),
                                Lang::En => {
                                    format!("Auto-repair failed for `{}`: {err}", tab.title)
                                }
                            });
                        }
                    }
                }

                if repaired_count > 1 {
                    let msg = match lang {
                        Lang::Zh => format!("已自动修复 {repaired_count} 个 PNG 文件"),
                        Lang::En => format!("Auto-repaired {repaired_count} PNG files"),
                    };
                    s.prefs.show_toast(ToastLevel::Success, msg);
                } else if let Some(msg) = repaired_summary {
                    s.prefs.show_toast(ToastLevel::Success, msg);
                } else if let Some(err_msg) = last_repair_err {
                    s.prefs.show_toast(ToastLevel::Warning, err_msg);
                }
            }

            if options.compare_mode.is_some() || options.overlay_mode.is_some() {
                for tab in &mut s.tabs {
                    if let Some(cmp) = options.compare_mode {
                        tab.compare_mode = cmp;
                    }
                    if let Some(ov) = options.overlay_mode {
                        tab.overlay_mode = ov;
                    }
                    tab.mark_dirty_render();
                }
            }

            // Honor explicit `--inspector <tab>`, or auto-focus `Repair` when the opened image is damaged.
            if let Some(inspector_tab) = options.inspector_tab {
                s.prefs.expert_inspector_tab = inspector_tab;
                let rail_tab = ToolRailTab::from_expert_inspector_tab(inspector_tab);
                if s.tabs.is_empty() {
                    s.prefs.active_rail_tab = rail_tab;
                    s.prefs.drawer_open = true;
                } else {
                    s.open_rail_tab(rail_tab);
                }
            } else if !s.tabs.is_empty() {
                s.auto_select_rail_for_active_tab();
            }

            // Keep initial launch crisp without triggering a drawer fade on frame 0.
            s.mode_transition_seq = 0;
        });

        let canvas = cx.new(|cx| CanvasView::new(store.clone(), window, cx));
        let easy_mode = cx.new(|cx| EasyModeView::new(store.clone(), window, cx));
        let expert_inspector = cx.new(|cx| ExpertInspectorView::new(store.clone(), window, cx));
        let chunk_editor_modal = cx.new(|cx| ChunkEditorModalView::new(store.clone(), window, cx));
        let scanline_modal = cx.new(|cx| ScanlineModalView::new(store.clone(), window, cx));
        let similarity_modal = cx.new(|cx| SimilarityModalView::new(store.clone(), window, cx));
        let authenticity_modal = cx.new(|cx| AuthenticityModalView::new(store.clone(), window, cx));

        let focus_handle = cx.focus_handle();
        window.focus(&focus_handle);

        let logo_img = load_embedded_logo_image();
        let sample_thumbs = build_sample_thumbnails();

        cx.observe(&store, |this, store, cx| {
            this.sync_toast_timer(&store, cx);
            this.drain_pending_app_actions(cx);
            cx.notify();
        })
        .detach();

        let (
            initial_lang,
            initial_auto_check_updates,
            initial_mode,
            initial_tab_id,
            initial_welcome,
            initial_rail_tab,
            initial_drawer_open,
            initial_chunk_editor_open,
            initial_scanline_modal_open,
            initial_similarity_modal_open,
            initial_authenticity_modal_open,
        ) = {
            let s = store.read(cx);
            (
                s.prefs.lang,
                s.prefs.auto_check_updates,
                s.prefs.workspace_mode,
                s.active_tab().map(|t| t.id),
                s.show_welcome_overlay,
                s.prefs.active_rail_tab,
                s.prefs.drawer_open,
                s.prefs.chunk_editor_modal.is_some(),
                s.prefs.scanline_modal_open,
                s.prefs.similarity_modal_open,
                s.show_authenticity_modal,
            )
        };

        window.set_window_title(localized_window_title(initial_lang));

        let mut app = Self {
            store: store.clone(),
            canvas,
            easy_mode,
            expert_inspector,
            chunk_editor_modal,
            scanline_modal,
            similarity_modal,
            authenticity_modal,
            focus_handle,
            logo_img,
            sample_thumbs,
            is_dragging_external: false,
            tab_scroll_handle: ScrollHandle::new(),
            welcome_scroll_handle: ScrollHandle::new(),
            settings_scroll_handle: ScrollHandle::new(),
            tab_health_cache: HashMap::new(),
            codes: codes::CodeScanner::default(),
            _theme_task: None,
            _toast_task: None,
            _update_check_task: None,
            _update_download_task: None,
            _auto_update_task: None,
            _onnx_download_task: None,
            last_toast_id: None,
            last_workspace_mode: initial_mode,
            last_active_tab_id: initial_tab_id,
            last_show_welcome: initial_welcome,
            last_rail_tab: initial_rail_tab,
            last_drawer_open: initial_drawer_open,
            last_chunk_editor_open: initial_chunk_editor_open,
            last_scanline_modal_open: initial_scanline_modal_open,
            last_similarity_modal_open: initial_similarity_modal_open,
            last_authenticity_modal_open: initial_authenticity_modal_open,
        };

        app.sync_toast_timer(&store, cx);

        let disable_auto_update = std::env::var("LOVELY_PNG_DISABLE_AUTO_UPDATE")
            .is_ok_and(|val| val.trim() == "1");
        if initial_auto_check_updates && !disable_auto_update {
            app._auto_update_task = Some(cx.spawn(async move |this, cx| {
                cx.background_executor()
                    .timer(Duration::from_millis(1500))
                    .await;
                let _ = this.update(cx, |this, cx| {
                    this.check_for_updates(true, cx);
                });
            }));
        }

        app
    }

    /// Refreshes cached damage & privacy status for open tabs only when `(tab.id, render_revision)` changes.
    fn refresh_tab_health_cache(&mut self, store: &AppStore) {
        self.tab_health_cache
            .retain(|id, _| store.tabs.iter().any(|t| t.id == *id));

        for tab in &store.tabs {
            let rev = tab.render_revision;
            let needs_update = self
                .tab_health_cache
                .get(&tab.id)
                .is_none_or(|(cached_rev, _)| *cached_rev != rev);
            if needs_update {
                let status = if !tab.is_png() {
                    TabHealthStatus::default()
                } else {
                    let is_damaged = !tab.doc.signature_valid
                        || tab.doc.chunks.iter().any(|c| !c.crc_valid)
                        || diagnose_png_repair(None, &tab.doc).is_damaged;
                    let has_privacy = !scan_privacy_report(&tab.doc).items.is_empty();
                    TabHealthStatus {
                        is_damaged,
                        has_privacy,
                    }
                };
                self.tab_health_cache.insert(tab.id, (rev, status));
            }
        }
    }

    /// Returns cached damage & privacy indicators for `tab_id`.
    pub(crate) fn tab_health(&self, tab_id: u64) -> TabHealthStatus {
        self.tab_health_cache
            .get(&tab_id)
            .map(|(_, status)| *status)
            .unwrap_or_default()
    }

    /// Schedules an adaptive auto-dismiss timer (`3.5s` for concise messages, `4.5s` for
    /// longer messages) whenever a new toast appears in `AppStore`.
    fn sync_toast_timer(&mut self, store: &Entity<AppStore>, cx: &mut Context<Self>) {
        let current_toast = store
            .read(cx)
            .prefs
            .toast
            .as_ref()
            .map(|t| (t.id, t.auto_dismiss_duration()));
        let current_toast_id = current_toast.map(|(id, _)| id);
        if current_toast_id == self.last_toast_id {
            return;
        }
        self.last_toast_id = current_toast_id;

        if let Some((toast_id, duration)) = current_toast {
            self._toast_task = Some(cx.spawn(async move |this, cx| {
                cx.background_executor().timer(duration).await;
                let _ = this.update(cx, |this, cx| {
                    this.store.update(cx, |s, cx| {
                        s.prefs.dismiss_toast(toast_id);
                        cx.notify();
                    });
                });
            }));
        } else {
            self._toast_task = None;
        }
    }

    pub fn dismiss_toast(&mut self, id: u64, cx: &mut Context<Self>) {
        self.store.update(cx, |s, cx| {
            s.prefs.dismiss_toast(id);
            cx.notify();
        });
    }

    fn start_theme_animation(&mut self, cx: &mut Context<Self>) {
        self._theme_task = Some(cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(16))
                    .await;
                let keep_going = this.update(cx, |this, cx| {
                    this.store.update(cx, |s, cx| {
                        let animating = s.prefs.step_theme_transition(0.12);
                        s.theme_animating = animating;
                        cx.notify();
                        animating
                    })
                });
                match keep_going {
                    Ok(true) => continue,
                    _ => break,
                }
            }
        }));
    }

    /// Toggles Light ↔ Dark theme with a smooth ~150ms interpolated crossfade loop.
    pub fn toggle_theme(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        window.focus(&self.focus_handle);
        self.store.update(cx, |s, cx| {
            s.prefs.toggle_theme(false);
            s.theme_animating = true;
            s.persist_prefs();
            cx.notify();
        });
        self.start_theme_animation(cx);
    }

    /// Switches to an explicit Light or Dark theme with smooth crossfade and persistence.
    pub fn set_theme_mode(&mut self, mode: ThemeMode, window: &mut Window, cx: &mut Context<Self>) {
        window.focus(&self.focus_handle);
        let changed = self.store.update(cx, |s, cx| {
            if s.prefs.theme_mode == mode {
                return false;
            }
            s.prefs.set_theme_mode(mode, false);
            s.theme_animating = true;
            s.persist_prefs();
            cx.notify();
            true
        });
        if changed {
            self.start_theme_animation(cx);
        }
    }

    pub fn toggle_lang(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        window.focus(&self.focus_handle);
        let next_lang = self.store.update(cx, |s, cx| {
            s.prefs.toggle_lang();
            s.persist_prefs();
            cx.notify();
            s.prefs.lang
        });
        window.set_window_title(localized_window_title(next_lang));
    }

    pub fn set_lang(&mut self, lang: Lang, window: &mut Window, cx: &mut Context<Self>) {
        window.focus(&self.focus_handle);
        let changed = self.store.update(cx, |s, cx| {
            if s.prefs.lang == lang {
                return false;
            }
            s.prefs.lang = lang;
            s.persist_prefs();
            cx.notify();
            true
        });
        if changed {
            window.set_window_title(localized_window_title(lang));
        }
    }

    pub fn set_default_safety_mode(&mut self, mode: EditSafetyMode, cx: &mut Context<Self>) {
        self.store.update(cx, |s, cx| {
            if s.prefs.default_safety_mode != mode {
                s.prefs.default_safety_mode = mode;
                s.persist_prefs();
                cx.notify();
            }
        });
    }

    pub fn toggle_auto_check_updates(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |s, cx| {
            s.prefs.auto_check_updates = !s.prefs.auto_check_updates;
            s.persist_prefs();
            cx.notify();
        });
    }

    pub fn toggle_check_prereleases(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |s, cx| {
            s.prefs.check_prereleases = !s.prefs.check_prereleases;
            s.persist_prefs();
            cx.notify();
        });
    }

    pub fn toggle_settings(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        window.focus(&self.focus_handle);
        self.store.update(cx, |s, cx| {
            let next = !s.prefs.settings_open;
            s.prefs.settings_open = next;
            if next {
                s.close_chunk_editor_modal();
                s.close_scanline_modal();
                s.close_similarity_modal();
                s.close_authenticity_modal();
            }
            cx.notify();
        });
    }

    pub fn close_settings(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        window.focus(&self.focus_handle);
        self.store.update(cx, |s, cx| {
            if s.prefs.settings_open {
                s.prefs.settings_open = false;
                cx.notify();
            }
        });
    }

    /// Queries GitHub Releases asynchronously on the background executor.
    /// When `silent` is `true`, only shows a toast if a newer release is available.
    pub fn check_for_updates(&mut self, silent: bool, cx: &mut Context<Self>) {
        let include_prereleases = {
            let store = self.store.read(cx);
            if store.prefs.update_state.is_busy() {
                return;
            }
            store.prefs.check_prereleases
        };

        self.store.update(cx, |s, cx| {
            s.prefs.update_state = UpdateState::Checking;
            cx.notify();
        });

        self._update_check_task = Some(cx.spawn(async move |this, cx| {
            let result = cx
                .background_executor()
                .spawn(async move { updater::check_github_updates(include_prereleases) })
                .await;

            let _ = this.update(cx, |this, cx| {
                this.store.update(cx, |s, cx| {
                    let lang = s.prefs.lang;
                    match result {
                        Ok(UpdateCheckOutcome::UpdateAvailable { current, release }) => {
                            let tag = release.tag_name.clone();
                            s.prefs.update_state = UpdateState::Available { current, release };
                            let msg = match lang {
                                Lang::Zh => format!("发现新版本 {tag}，可在设置中查看并更新"),
                                Lang::En => format!("New version {tag} available in Settings"),
                            };
                            s.prefs.show_toast(ToastLevel::Info, msg);
                        }
                        Ok(UpdateCheckOutcome::UpToDate { current, release }) => {
                            let cur = current.clone();
                            s.prefs.update_state = UpdateState::UpToDate { current, release };
                            if !silent {
                                let msg = match lang {
                                    Lang::Zh => format!("当前已是最新版本 v{cur}"),
                                    Lang::En => format!("Already up to date (v{cur})"),
                                };
                                s.prefs.show_toast(ToastLevel::Success, msg);
                            }
                        }
                        Ok(UpdateCheckOutcome::NoReleasesYet { current }) => {
                            let cur = current.clone();
                            s.prefs.update_state = UpdateState::NoReleasesYet { current };
                            if !silent {
                                let msg = match lang {
                                    Lang::Zh => format!("GitHub 仓库暂未发布正式版本（当前 v{cur}）"),
                                    Lang::En => {
                                        format!("No GitHub releases published yet (current v{cur})")
                                    }
                                };
                                s.prefs.show_toast(ToastLevel::Info, msg);
                            }
                        }
                        Err(err) => {
                            if silent {
                                s.prefs.update_state = UpdateState::Idle;
                            } else {
                                s.prefs.update_state = UpdateState::Error(err.clone());
                                let msg = match lang {
                                    Lang::Zh => format!("检查更新失败：{err}"),
                                    Lang::En => format!("Update check failed: {err}"),
                                };
                                s.prefs.show_toast(ToastLevel::Warning, msg);
                            }
                        }
                    }
                    cx.notify();
                });
            });
        }));
    }

    /// Streams the Windows release asset from `UpdateState::Available` on a background thread
    /// while polling an atomic progress counter every 120ms to update the UI smoothly.
    pub fn download_available_update(&mut self, cx: &mut Context<Self>) {
        let (release, asset) = {
            let store = self.store.read(cx);
            match &store.prefs.update_state {
                UpdateState::Available { release, .. } => {
                    let Some(asset) = release.windows_asset.clone() else {
                        return;
                    };
                    (release.clone(), asset)
                }
                _ => return,
            }
        };

        let initial_total = (asset.size_bytes > 0).then_some(asset.size_bytes);
        self.store.update(cx, |s, cx| {
            s.prefs.update_state = UpdateState::Downloading {
                release: release.clone(),
                downloaded_bytes: 0,
                total_bytes: initial_total,
            };
            cx.notify();
        });

        let downloaded_atomic = Arc::new(AtomicU64::new(0));
        let total_atomic = Arc::new(AtomicU64::new(asset.size_bytes));
        let done_flag = Arc::new(AtomicBool::new(false));
        let result_slot: Arc<Mutex<Option<Result<PathBuf, String>>>> = Arc::new(Mutex::new(None));

        let dl_bg = downloaded_atomic.clone();
        let tot_bg = total_atomic.clone();
        let done_bg = done_flag.clone();
        let result_bg = result_slot.clone();
        cx.background_executor()
            .spawn(async move {
                let outcome = updater::download_release_asset(&asset, |downloaded, total| {
                    dl_bg.store(downloaded, Ordering::Relaxed);
                    if let Some(t) = total {
                        tot_bg.store(t, Ordering::Relaxed);
                    }
                });
                if let Ok(mut guard) = result_bg.lock() {
                    *guard = Some(outcome);
                }
                done_bg.store(true, Ordering::Release);
            })
            .detach();

        self._update_download_task = Some(cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(120))
                    .await;

                let dl = downloaded_atomic.load(Ordering::Relaxed);
                let tot_raw = total_atomic.load(Ordering::Relaxed);
                let tot = (tot_raw > 0).then_some(tot_raw);
                let finished = done_flag.load(Ordering::Acquire);

                if finished {
                    let outcome = result_slot
                        .lock()
                        .ok()
                        .and_then(|mut guard| guard.take())
                        .unwrap_or_else(|| {
                            Err("Update download terminated without a result.".to_string())
                        });
                    let release_done = release.clone();
                    let _ = this.update(cx, |this, cx| {
                        this.store.update(cx, |s, cx| {
                            let lang = s.prefs.lang;
                            match outcome {
                                Ok(downloaded_path) => {
                                    let tag = release_done.tag_name.clone();
                                    s.prefs.update_state = UpdateState::ReadyToInstall {
                                        release: release_done,
                                        downloaded_path,
                                    };
                                    let msg = match lang {
                                        Lang::Zh => {
                                            format!("更新包 {tag} 已下载完成，可在设置中立即更新")
                                        }
                                        Lang::En => format!(
                                            "Update {tag} downloaded and ready to install in Settings"
                                        ),
                                    };
                                    s.prefs.show_toast(ToastLevel::Success, msg);
                                }
                                Err(err) => {
                                    s.prefs.update_state = UpdateState::Error(err.clone());
                                    let msg = match lang {
                                        Lang::Zh => format!("下载更新失败：{err}"),
                                        Lang::En => format!("Update download failed: {err}"),
                                    };
                                    s.prefs.show_toast(ToastLevel::Error, msg);
                                }
                            }
                            cx.notify();
                        });
                    });
                    break;
                }

                let keep_going = this.update(cx, |this, cx| {
                    this.store.update(cx, |s, cx| {
                        if let UpdateState::Downloading {
                            downloaded_bytes,
                            total_bytes,
                            ..
                        } = &mut s.prefs.update_state
                        {
                            if *downloaded_bytes != dl || *total_bytes != tot {
                                *downloaded_bytes = dl;
                                *total_bytes = tot;
                                cx.notify();
                            }
                            true
                        } else {
                            false
                        }
                    })
                });
                if !matches!(keep_going, Ok(true)) {
                    break;
                }
            }
        }));
    }

    /// Launches the Windows self-update helper script or reveals a downloaded archive in Explorer.
    pub fn apply_downloaded_update(&mut self, cx: &mut Context<Self>) {
        let downloaded_path = {
            let store = self.store.read(cx);
            match &store.prefs.update_state {
                UpdateState::ReadyToInstall {
                    downloaded_path, ..
                } => downloaded_path.clone(),
                _ => return,
            }
        };

        match updater::launch_windows_self_update(&downloaded_path) {
            Ok(SelfUpdateAction::RestartingViaScript) => {
                cx.quit();
            }
            Ok(SelfUpdateAction::OpenedFolder(path)) => {
                let name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("LovelyPNG-update")
                    .to_string();
                self.store.update(cx, |s, cx| {
                    let msg = match s.prefs.lang {
                        Lang::Zh => format!("已在资源管理器中打开更新包：{name}"),
                        Lang::En => format!("Revealed update package in Explorer: {name}"),
                    };
                    s.prefs.show_toast(ToastLevel::Success, msg);
                    cx.notify();
                });
            }
            Err(err) => {
                self.store.update(cx, |s, cx| {
                    s.prefs.update_state = UpdateState::Error(err.clone());
                    let msg = match s.prefs.lang {
                        Lang::Zh => format!("启动更新失败：{err}"),
                        Lang::En => format!("Failed to apply update: {err}"),
                    };
                    s.prefs.show_toast(ToastLevel::Error, msg);
                    cx.notify();
                });
            }
        }
    }

    /// Selects a V2 Icon Rail panel; re-clicking the active panel collapses the drawer for a ~96% canvas.
    pub fn select_rail_tab(
        &mut self,
        tab: ToolRailTab,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        window.focus(&self.focus_handle);
        self.store.update(cx, |s, cx| {
            if s.tabs.is_empty() {
                s.prefs.active_rail_tab = tab;
                s.prefs.drawer_open = true;
                s.show_welcome_overlay = true;
            } else {
                s.select_rail_tab(tab);
            }
            cx.notify();
        });
    }

    pub fn toggle_welcome_overlay(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        window.focus(&self.focus_handle);
        self.store.update(cx, |s, cx| {
            if s.tabs.is_empty() {
                s.show_welcome_overlay = true;
            } else {
                s.show_welcome_overlay = !s.show_welcome_overlay;
            }
            cx.notify();
        });
    }

    pub fn dismiss_welcome_overlay(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |s, cx| {
            if !s.tabs.is_empty() {
                s.show_welcome_overlay = false;
                cx.notify();
            }
        });
    }

    pub fn select_tab(&mut self, idx: usize, window: &mut Window, cx: &mut Context<Self>) {
        window.focus(&self.focus_handle);
        self.store.update(cx, |s, cx| {
            s.select_tab(idx);
            cx.notify();
        });
    }

    pub fn close_tab(&mut self, idx: usize, window: &mut Window, cx: &mut Context<Self>) {
        window.focus(&self.focus_handle);
        self.store.update(cx, |s, cx| {
            s.close_tab(idx, window);
            cx.notify();
        });
    }

    pub fn close_active_tab(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(idx) = self.store.read(cx).active_tab {
            self.close_tab(idx, window, cx);
        }
    }

    pub fn undo(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |s, cx| {
            let lang = s.prefs.lang;
            if let Some(label) = s.active_tab_mut().and_then(|t| t.undo()) {
                let msg = match lang {
                    Lang::Zh => format!("已撤销：{label}"),
                    Lang::En => format!("Undid: {label}"),
                };
                s.prefs.show_toast(ToastLevel::Info, msg);
                cx.notify();
            }
        });
    }

    pub fn redo(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |s, cx| {
            let lang = s.prefs.lang;
            if let Some(label) = s.active_tab_mut().and_then(|t| t.redo()) {
                let msg = match lang {
                    Lang::Zh => format!("已重做：{label}"),
                    Lang::En => format!("Redid: {label}"),
                };
                s.prefs.show_toast(ToastLevel::Info, msg);
                cx.notify();
            }
        });
    }

    pub fn open_sample_by_id(&mut self, sample_id: &str, cx: &mut Context<Self>) {
        self.store.update(cx, |s, cx| {
            let lang = s.prefs.lang;
            match s.open_sample(sample_id) {
                Ok(idx) => {
                    let title = s
                        .tabs
                        .get(idx)
                        .map(|t| t.title.clone())
                        .unwrap_or_else(|| sample_id.to_string());
                    s.auto_select_rail_for_active_tab();
                    let msg = match lang {
                        Lang::Zh => format!("已打开内置示例：{title}"),
                        Lang::En => format!("Opened built-in sample: {title}"),
                    };
                    s.prefs.show_toast(ToastLevel::Success, msg);
                }
                Err(err) => {
                    let msg = match lang {
                        Lang::Zh => format!("加载示例失败：{err}"),
                        Lang::En => format!("Failed to open sample: {err}"),
                    };
                    s.prefs.show_toast(ToastLevel::Error, msg);
                }
            }
            cx.notify();
        });
    }

    /// Opens a native multi-file picker (`rfd`) on a dedicated STA thread inside the background
    /// executor so Windows COM STA never fails and the UI stays fluid.
    pub fn open_file_dialog(&mut self, cx: &mut Context<Self>) {
        let lang = self.store.read(cx).prefs.lang;
        let dialog_title = tr(lang, "选择图片文件", "Open Image Files").to_string();
        let all_images_label = tr(
            lang,
            "图片文件 (PNG/JPG/WebP/BMP/GIF/TIFF)",
            "Image Files (PNG/JPG/WebP/BMP/GIF/TIFF)",
        )
        .to_string();

        cx.spawn(async move |this, cx| {
            let picked = cx
                .background_executor()
                .spawn(async move {
                    std::thread::spawn(move || {
                        rfd::FileDialog::new()
                            .set_title(&dialog_title)
                            .add_filter(
                                &all_images_label,
                                &[
                                    "png", "apng", "jpg", "jpeg", "webp", "bmp", "gif", "tif",
                                    "tiff",
                                ],
                            )
                            .add_filter("PNG / APNG", &["png", "apng"])
                            .add_filter("JPEG / WebP", &["jpg", "jpeg", "webp"])
                            .pick_files()
                    })
                    .join()
                    .ok()
                    .flatten()
                })
                .await;

            if let Some(paths) = picked {
                let _ = this.update(cx, |this, cx| {
                    this.open_files_from_paths(paths, cx);
                });
            }
        })
        .detach();
    }

    /// Reads and opens one or more local image files (PNG, APNG, JPEG, WebP, BMP, GIF, TIFF)
    /// in new tabs with clear toast feedback.
    pub fn open_files_from_paths(&mut self, paths: Vec<PathBuf>, cx: &mut Context<Self>) {
        if paths.is_empty() {
            return;
        }

        self.store.update(cx, |s, cx| {
            let lang = s.prefs.lang;
            let mut opened_titles = Vec::new();
            let mut rescued_files: Vec<(String, usize)> = Vec::new();
            let mut skipped_unsupported = Vec::new();
            let mut last_error: Option<String> = None;

            for path in paths {
                if !path.is_file() {
                    continue;
                }
                let file_name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("image.png")
                    .to_string();

                let bytes = match std::fs::read(&path) {
                    Ok(b) => b,
                    Err(err) => {
                        last_error = Some(match lang {
                            Lang::Zh => format!("无法读取 `{file_name}`：{err}"),
                            Lang::En => format!("Could not read `{file_name}`: {err}"),
                        });
                        continue;
                    }
                };

                let detected_fmt = detect_image_format(&bytes, Some(&path));
                let has_supported_ext = is_supported_image_extension(&path);
                let has_png_sig = bytes.starts_with(&PNG_SIGNATURE)
                    || bytes.windows(4).take(1024).any(|w| w == b"\x89PNG");
                if detected_fmt == ImageSourceFormat::Other && !has_supported_ext && !has_png_sig {
                    skipped_unsupported.push(file_name);
                    continue;
                }

                match open_bytes_with_raw_rescue(s, file_name.clone(), Some(path), &bytes) {
                    Ok(OpenBytesOutcome::Opened) => opened_titles.push(file_name),
                    Ok(OpenBytesOutcome::RescuedByRawRepair(action_count)) => {
                        rescued_files.push((file_name, action_count));
                    }
                    Err(err) => {
                        last_error = Some(match lang {
                            Lang::Zh => format!("解析 `{file_name}` 失败：{err}"),
                            Lang::En => format!("Failed to parse `{file_name}`: {err}"),
                        });
                    }
                }
            }

            let total_opened = opened_titles.len() + rescued_files.len();
            if total_opened > 0 {
                s.auto_select_rail_for_active_tab();
                let msg = if !rescued_files.is_empty() {
                    if total_opened == 1 {
                        let (name, actions) = &rescued_files[0];
                        match lang {
                            Lang::Zh => format!(
                                "已通过原始字节重同步抢救打开 {name}（{actions} 项底层恢复）"
                            ),
                            Lang::En => format!(
                                "Rescued `{name}` via raw byte recovery ({actions} fix(es))"
                            ),
                        }
                    } else {
                        let rescued = rescued_files.len();
                        match lang {
                            Lang::Zh => format!(
                                "已打开 {total_opened} 个图片文件（其中 {rescued} 个经原始字节重同步抢救恢复）"
                            ),
                            Lang::En => format!(
                                "Opened {total_opened} image files ({rescued} rescued via raw byte recovery)"
                            ),
                        }
                    }
                } else if opened_titles.len() == 1 {
                    let name = &opened_titles[0];
                    match lang {
                        Lang::Zh => format!("已打开 {name}"),
                        Lang::En => format!("Opened {name}"),
                    }
                } else {
                    match lang {
                        Lang::Zh => format!("已批量打开 {total_opened} 个图片文件"),
                        Lang::En => format!("Opened {total_opened} image files"),
                    }
                };
                s.prefs.show_toast(ToastLevel::Success, msg);
            } else if let Some(err_msg) = last_error {
                s.prefs.show_toast(ToastLevel::Error, err_msg);
            } else if !skipped_unsupported.is_empty() {
                let first = &skipped_unsupported[0];
                let msg = match lang {
                    Lang::Zh => format!(
                        "暂不支持该文件格式（已忽略 `{first}`），支持 PNG / JPG / WebP / BMP / GIF / TIFF"
                    ),
                    Lang::En => format!(
                        "Unsupported file format (skipped `{first}`). Supported: PNG / JPG / WebP / BMP / GIF / TIFF"
                    ),
                };
                s.prefs.show_toast(ToastLevel::Warning, msg);
            }

            cx.notify();
        });
    }

    /// Converts the active non-PNG generic image tab into a new editable lossless PNG tab.
    pub fn convert_active_tab_to_png(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |s, cx| {
            if let Err(err) = s.convert_active_tab_to_png() {
                s.prefs.show_toast(ToastLevel::Warning, err);
            }
            cx.notify();
        });
    }

    /// Saves or exports the active document tab.
    ///
    /// On non-PNG generic inspection tabs, converts the image into a new editable lossless PNG tab
    /// instead of exporting raw PNG chunks.
    ///
    /// Checks `validate_document`: if spec errors exist and `safety_mode != FreeExperiment`,
    /// warns via Toast instead of writing a broken file. In `FreeExperiment`, exports raw bytes cleanly.
    pub fn save_active_tab(&mut self, save_as: bool, cx: &mut Context<Self>) {
        let is_non_png = self
            .store
            .read(cx)
            .active_tab()
            .is_some_and(|tab| !tab.is_png());
        if is_non_png {
            self.convert_active_tab_to_png(cx);
            return;
        }
        let (lang, tab_snapshot) = {
            let store = self.store.read(cx);
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab() else {
                return;
            };
            let issues = validate_document(&tab.doc);
            let error_count = issues
                .iter()
                .filter(|i| i.severity == ValidationSeverity::Error)
                .count();
            (
                lang,
                (
                    tab.id,
                    tab.title.clone(),
                    tab.file_path.clone(),
                    tab.is_sample,
                    tab.safety_mode,
                    error_count,
                    tab.doc.to_bytes(),
                ),
            )
        };

        let (tab_id, title, file_path, is_sample, safety_mode, error_count, bytes) = tab_snapshot;

        if error_count > 0 && safety_mode != EditSafetyMode::FreeExperiment {
            self.store.update(cx, |s, cx| {
                let msg = match lang {
                    Lang::Zh => format!(
                        "检测到 {error_count} 处 PNG 规范错误，已拦截保存。请在「智能修复」或「深度分析」中修复，或切至「自由实验」强制导出。"
                    ),
                    Lang::En => format!(
                        "Save blocked: {error_count} PNG spec error(s). Fix them in Smart Repair or Deep Analysis, or switch to Free Experiment to export raw bytes."
                    ),
                };
                s.prefs.show_toast(ToastLevel::Warning, msg);
                cx.notify();
            });
            return;
        }

        let is_free_with_errors = error_count > 0;
        let direct_path = if !save_as && !is_sample {
            file_path.clone()
        } else {
            None
        };

        let dialog_title = tr(
            lang,
            if save_as {
                "另存为 PNG 文件"
            } else {
                "保存 PNG 文件"
            },
            if save_as {
                "Save PNG As"
            } else {
                "Save PNG File"
            },
        )
        .to_string();

        let suggested_name = sanitize_suggested_filename(&title);
        let initial_dir = file_path
            .as_ref()
            .and_then(|p| p.parent())
            .map(Path::to_path_buf);

        cx.spawn(async move |this, cx| {
            let target_path = if let Some(path) = direct_path {
                Some(path)
            } else {
                cx.background_executor()
                    .spawn(async move {
                        std::thread::spawn(move || {
                            let mut dialog = rfd::FileDialog::new()
                                .set_title(&dialog_title)
                                .add_filter("PNG Image", &["png"])
                                .add_filter("APNG Animation", &["apng"])
                                .set_file_name(&suggested_name);
                            if let Some(dir) = initial_dir {
                                if dir.exists() {
                                    dialog = dialog.set_directory(dir);
                                }
                            }
                            dialog.save_file().map(ensure_png_extension)
                        })
                        .join()
                        .ok()
                        .flatten()
                    })
                    .await
            };

            let Some(dest_path) = target_path else {
                return;
            };

            let byte_len = bytes.len();
            let write_path = dest_path.clone();
            let write_res = cx
                .background_executor()
                .spawn(async move { std::fs::write(&write_path, &bytes) })
                .await;

            let _ = this.update(cx, |this, cx| {
                this.store.update(cx, |s, cx| {
                    let lang = s.prefs.lang;
                    match write_res {
                        Ok(()) => {
                            let saved_name = dest_path
                                .file_name()
                                .and_then(|n| n.to_str())
                                .unwrap_or("output.png")
                                .to_string();
                            if let Some(tab) = s.tabs.iter_mut().find(|t| t.id == tab_id) {
                                tab.mark_saved(Some(dest_path.clone()));
                            }
                            let size_str = format_bytes(byte_len);
                            let msg = if is_free_with_errors {
                                match lang {
                                    Lang::Zh => format!(
                                        "已按自由实验模式导出原始字节至 {saved_name}（{size_str}）"
                                    ),
                                    Lang::En => format!(
                                        "Exported raw experimental bytes to {saved_name} ({size_str})"
                                    ),
                                }
                            } else {
                                match lang {
                                    Lang::Zh => format!("已保存至 {saved_name}（{size_str}）"),
                                    Lang::En => format!("Saved to {saved_name} ({size_str})"),
                                }
                            };
                            s.prefs.show_toast(ToastLevel::Success, msg);
                        }
                        Err(err) => {
                            let msg = match lang {
                                Lang::Zh => format!("保存失败：{err}"),
                                Lang::En => format!("Save failed: {err}"),
                            };
                            s.prefs.show_toast(ToastLevel::Error, msg);
                        }
                    }
                    cx.notify();
                });
            });
        })
        .detach();
    }

    /// Drains deferred shell actions queued on `AppStore::pending_app_actions` by child views.
    fn drain_pending_app_actions(&mut self, cx: &mut Context<Self>) {
        if self.store.read(cx).pending_app_actions.is_empty() {
            return;
        }
        let actions = self.store.update(cx, |s, _| s.take_pending_app_actions());
        for action in actions {
            match action {
                PendingAppAction::ExportAuthenticityHtml => {
                    self.export_authenticity_html_report(cx);
                }
                PendingAppAction::ExportAuthenticityJson => {
                    self.export_authenticity_json_report(cx);
                }
                PendingAppAction::RunAuthenticityOnnxInference => {
                    self.trigger_authenticity_onnx_inference(cx);
                }
                PendingAppAction::DownloadAuthenticityOnnxModel => {
                    self.start_authenticity_onnx_download(None, cx);
                }
                PendingAppAction::DownloadAiBackend(backend) => {
                    self.start_authenticity_onnx_download(Some(backend), cx);
                }
                PendingAppAction::PickCustomOnnxModel => {
                    self.pick_custom_onnx_model_dialog(cx);
                }
                PendingAppAction::RunMultiModelEnsemble => {
                    self.trigger_multi_model_ensemble(cx);
                }
                PendingAppAction::DownloadRecommendedEnsembleBundle => {
                    self.start_recommended_ensemble_bundle_download(cx);
                }
            }
        }
    }

    /// Exports a self-contained HTML5 forensic report for the active tab via a native STA file
    /// save dialog (`rfd::FileDialog` inside `std::thread::spawn`).
    pub fn export_authenticity_html_report(&mut self, cx: &mut Context<Self>) {
        let snapshot = self.store.update(cx, |s, _| {
            let lang = s.prefs.lang;
            let _ = s.ensure_authenticity_report()?;
            let tab = s.active_tab()?;
            let cache = tab.authenticity_cache.as_ref()?;
            let main_preview = tab.mod_decode.as_ref().map(|d| d.image.clone()).or_else(|| {
                tab.is_png()
                    .then(|| {
                        decode_document(&tab.doc, &tab.preview_options)
                            .ok()
                            .map(|d| d.image)
                    })
                    .flatten()
            });
            let ela_overlay = cache.cached_ela_rgba.clone().or_else(|| {
                main_preview
                    .as_ref()
                    .map(|img| render_ela_overlay(img, tab.ela_quality, tab.ela_scale))
            });
            Some((
                lang,
                tab.title.clone(),
                tab.file_path.clone(),
                cache.report.clone(),
                main_preview,
                ela_overlay,
            ))
        });

        let Some((lang, title, file_path, report, main_preview, ela_overlay)) = snapshot else {
            return;
        };

        let dialog_title = tr(
            lang,
            "导出真伪与溯源 HTML 取证报告",
            "Export Authenticity HTML Forensic Report",
        )
        .to_string();
        let suggested_name = sanitize_report_export_filename(&title, "html");
        let initial_dir = file_path
            .as_ref()
            .and_then(|p| p.parent())
            .map(Path::to_path_buf);

        cx.spawn(async move |this, cx| {
            let target_path = cx
                .background_executor()
                .spawn(async move {
                    std::thread::spawn(move || {
                        let mut dialog = rfd::FileDialog::new()
                            .set_title(&dialog_title)
                            .add_filter("HTML Forensic Report", &["html", "htm"])
                            .set_file_name(&suggested_name);
                        if let Some(dir) = initial_dir {
                            if dir.exists() {
                                dialog = dialog.set_directory(dir);
                            }
                        }
                        dialog
                            .save_file()
                            .map(|p| ensure_file_extension(p, "html", &["html", "htm"]))
                    })
                    .join()
                    .ok()
                    .flatten()
                })
                .await;

            let Some(dest_path) = target_path else {
                return;
            };

            let write_path = dest_path.clone();
            let write_res = cx
                .background_executor()
                .spawn(async move {
                    let html = export_authenticity_report_html(
                        &report,
                        main_preview.as_ref(),
                        ela_overlay.as_ref(),
                    );
                    let byte_len = html.len();
                    std::fs::write(&write_path, html.as_bytes()).map(|()| byte_len)
                })
                .await;

            let _ = this.update(cx, |this, cx| {
                this.store.update(cx, |s, cx| {
                    let lang = s.prefs.lang;
                    match write_res {
                        Ok(byte_len) => {
                            let display_path = dest_path.display().to_string();
                            let size_str = format_bytes(byte_len);
                            let msg = match lang {
                                Lang::Zh => {
                                    format!("已导出 HTML 取证报告至 {display_path}（{size_str}）")
                                }
                                Lang::En => {
                                    format!(
                                        "Exported HTML forensic report to {display_path} ({size_str})"
                                    )
                                }
                            };
                            s.prefs.show_toast(ToastLevel::Success, msg);
                        }
                        Err(err) => {
                            let msg = match lang {
                                Lang::Zh => format!("导出 HTML 取证报告失败：{err}"),
                                Lang::En => format!("Failed to export HTML forensic report: {err}"),
                            };
                            s.prefs.show_toast(ToastLevel::Error, msg);
                        }
                    }
                    cx.notify();
                });
            });
        })
        .detach();
    }

    /// Exports a structured JSON forensic report for the active tab via a native STA file save
    /// dialog (`rfd::FileDialog` inside `std::thread::spawn`).
    pub fn export_authenticity_json_report(&mut self, cx: &mut Context<Self>) {
        let snapshot = self.store.update(cx, |s, _| {
            let lang = s.prefs.lang;
            let _ = s.ensure_authenticity_report()?;
            let tab = s.active_tab()?;
            let cache = tab.authenticity_cache.as_ref()?;
            Some((
                lang,
                tab.title.clone(),
                tab.file_path.clone(),
                cache.report.clone(),
            ))
        });

        let Some((lang, title, file_path, report)) = snapshot else {
            return;
        };

        let json_payload = match export_authenticity_report_json(&report) {
            Ok(json) => json,
            Err(err) => {
                self.store.update(cx, |s, cx| {
                    let msg = match s.prefs.lang {
                        Lang::Zh => format!("序列化 JSON 取证报告失败：{err}"),
                        Lang::En => format!("Failed to serialize JSON forensic report: {err}"),
                    };
                    s.prefs.show_toast(ToastLevel::Error, msg);
                    cx.notify();
                });
                return;
            }
        };

        let dialog_title = tr(
            lang,
            "导出真伪与溯源 JSON 取证报告",
            "Export Authenticity JSON Forensic Report",
        )
        .to_string();
        let suggested_name = sanitize_report_export_filename(&title, "json");
        let initial_dir = file_path
            .as_ref()
            .and_then(|p| p.parent())
            .map(Path::to_path_buf);

        cx.spawn(async move |this, cx| {
            let target_path = cx
                .background_executor()
                .spawn(async move {
                    std::thread::spawn(move || {
                        let mut dialog = rfd::FileDialog::new()
                            .set_title(&dialog_title)
                            .add_filter("JSON Forensic Report", &["json"])
                            .set_file_name(&suggested_name);
                        if let Some(dir) = initial_dir {
                            if dir.exists() {
                                dialog = dialog.set_directory(dir);
                            }
                        }
                        dialog
                            .save_file()
                            .map(|p| ensure_file_extension(p, "json", &["json"]))
                    })
                    .join()
                    .ok()
                    .flatten()
                })
                .await;

            let Some(dest_path) = target_path else {
                return;
            };

            let byte_len = json_payload.len();
            let write_path = dest_path.clone();
            let write_res = cx
                .background_executor()
                .spawn(async move { std::fs::write(&write_path, json_payload.as_bytes()) })
                .await;

            let _ = this.update(cx, |this, cx| {
                this.store.update(cx, |s, cx| {
                    let lang = s.prefs.lang;
                    match write_res {
                        Ok(()) => {
                            let display_path = dest_path.display().to_string();
                            let size_str = format_bytes(byte_len);
                            let msg = match lang {
                                Lang::Zh => {
                                    format!("已导出 JSON 取证报告至 {display_path}（{size_str}）")
                                }
                                Lang::En => {
                                    format!(
                                        "Exported JSON forensic report to {display_path} ({size_str})"
                                    )
                                }
                            };
                            s.prefs.show_toast(ToastLevel::Success, msg);
                        }
                        Err(err) => {
                            let msg = match lang {
                                Lang::Zh => format!("导出 JSON 取证报告失败：{err}"),
                                Lang::En => format!("Failed to export JSON forensic report: {err}"),
                            };
                            s.prefs.show_toast(ToastLevel::Error, msg);
                        }
                    }
                    cx.notify();
                });
            });
        })
        .detach();
    }

    /// Runs offline ONNX neural inference in the background for the active tab and fuses the
    /// result into both `authenticity_cache` and `ai_detect_cache` via
    /// `AppStore::apply_authenticity_neural_result`.
    pub fn trigger_authenticity_onnx_inference(&mut self, cx: &mut Context<Self>) {
        let job = self.store.update(cx, |s, _| {
            if s.prefs.ai_model_download_state.is_downloading() {
                return None;
            }
            let preset = s.prefs.ai_model_preset;
            let custom_path = s.prefs.ai_custom_model_path.clone();
            let options = s.prefs.ai_inference_options();
            let desired_key = s.prefs.ai_neural_config_key();

            if !onnx_ai::is_runtime_installed()
                || !onnx_ai::is_model_installed(preset, custom_path.as_deref())
            {
                return None;
            }

            let _ = s.ensure_authenticity_report()?;
            let tab = s.active_tab_mut()?;
            let tab_id = tab.id;
            let (revision, should_skip) = tab.authenticity_cache.as_ref().map(|c| {
                (
                    c.revision,
                    c.neural_running || c.ensemble_running || c.neural_config_key == desired_key,
                )
            })?;
            if should_skip {
                return None;
            }
            let decoded = tab.mod_decode.as_ref().map(|d| d.image.clone()).or_else(|| {
                tab.is_png()
                    .then(|| {
                        decode_document(&tab.doc, &tab.preview_options)
                            .ok()
                            .map(|d| d.image)
                    })
                    .flatten()
            })?;

            if let Some(cache) = tab.authenticity_cache.as_mut() {
                cache.neural_running = true;
                cache.neural_error = None;
            }
            if let Some(ai_cache) = tab.ai_detect_cache.as_mut() {
                ai_cache.neural_running = true;
                ai_cache.neural_error = None;
            }

            Some((
                tab_id,
                revision,
                desired_key,
                decoded,
                preset,
                custom_path,
                options,
            ))
        });

        let Some((
            tab_id,
            revision,
            desired_key,
            img_clone,
            preset,
            custom_path,
            options,
        )) = job
        else {
            return;
        };

        cx.notify();

        let store = self.store.clone();
        cx.spawn(async move |_this, cx| {
            let outcome = cx
                .background_executor()
                .spawn(async move {
                    onnx_ai::run_onnx_ai_inference(
                        &img_clone,
                        preset,
                        custom_path.as_deref(),
                        options,
                    )
                })
                .await;

            let _ = store.update(cx, |s, cx| {
                let current_key = s.prefs.ai_neural_config_key();
                // An ensemble may have finished while automatic single-model
                // inference was still running. Its result takes precedence.
                let still_running = s.tabs.iter().find(|t| t.id == tab_id)
                    .and_then(|t| t.authenticity_cache.as_ref())
                    .is_some_and(|c| c.revision == revision && c.neural_running);
                if !still_running {
                    return;
                }
                if current_key == desired_key {
                    match outcome {
                        Ok(neural_out) => {
                            s.apply_authenticity_neural_result(
                                tab_id,
                                revision,
                                desired_key,
                                neural_out.into(),
                            );
                        }
                        Err(err) => {
                            s.apply_authenticity_neural_error(tab_id, revision, desired_key, err);
                        }
                    }
                } else if let Some(tab) = s.tabs.iter_mut().find(|t| t.id == tab_id) {
                    if let Some(cache) = tab.authenticity_cache.as_mut() {
                        if cache.revision == revision {
                            cache.neural_running = false;
                        }
                    }
                    if let Some(ai_cache) = tab.ai_detect_cache.as_mut() {
                        ai_cache.neural_running = false;
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// Streams the ONNX Runtime DLL and selected neural model preset in the background with live
    /// progress polling, then automatically triggers `trigger_authenticity_onnx_inference`.
    pub fn start_authenticity_onnx_download(
        &mut self,
        backend: Option<onnx_ai::InferenceBackend>,
        cx: &mut Context<Self>,
    ) {
        let (preset, use_cn_mirror, custom_path) = {
            let store = self.store.read(cx);
            if matches!(
                store.prefs.ai_model_download_state,
                AiModelDownloadState::Downloading { .. }
            ) {
                return;
            }
            (
                store.prefs.ai_model_preset,
                store.prefs.ai_use_cn_mirror,
                store.prefs.ai_custom_model_path.clone(),
            )
        };

        self.store.update(cx, |s, cx| {
            s.prefs.ai_model_download_state = AiModelDownloadState::Downloading {
                preset,
                stage: DownloadStage::RuntimeProbe,
                downloaded_bytes: 0,
                total_bytes: None,
                stage_label_zh: backend.map(|b| format!("正在下载并校验 {} 运行库…", b.label())),
                stage_label_en: backend.map(|b| format!("Downloading and verifying {}…", b.label())),
                is_ensemble_bundle: false,
            };
            cx.notify();
        });

        let stage_atomic = Arc::new(AtomicU8::new(0));
        let downloaded_atomic = Arc::new(AtomicU64::new(0));
        let total_atomic = Arc::new(AtomicU64::new(0));
        let done_flag = Arc::new(AtomicBool::new(false));
        let result_slot: Arc<Mutex<Option<Result<(), String>>>> = Arc::new(Mutex::new(None));

        let st_bg = stage_atomic.clone();
        let dl_bg = downloaded_atomic.clone();
        let tot_bg = total_atomic.clone();
        let done_bg = done_flag.clone();
        let res_bg = result_slot.clone();
        cx.background_executor()
            .spawn(async move {
                let progress = |stage, downloaded, total: Option<u64>| {
                    let code = match stage {
                        DownloadStage::RuntimeProbe => 0,
                        DownloadStage::RuntimeDownload => 1,
                        DownloadStage::RuntimeExtract => 2,
                        DownloadStage::ModelDownload => 3,
                        DownloadStage::Completed => 4,
                    };
                    st_bg.store(code, Ordering::Relaxed);
                    dl_bg.store(downloaded, Ordering::Relaxed);
                    tot_bg.store(total.unwrap_or(0), Ordering::Relaxed);
                };
                let outcome = if let Some(backend) = backend {
                    backend.install(|n, total| progress(DownloadStage::RuntimeDownload, n, total))
                } else {
                    onnx_ai::download_runtime_and_model(
                        preset, use_cn_mirror, custom_path.as_deref(), progress,
                    )
                };
                if let Ok(mut guard) = res_bg.lock() {
                    *guard = Some(outcome);
                }
                done_bg.store(true, Ordering::Release);
            })
            .detach();

        self._onnx_download_task = Some(cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(120))
                    .await;

                let stage = match stage_atomic.load(Ordering::Relaxed) {
                    0 => DownloadStage::RuntimeProbe,
                    1 => DownloadStage::RuntimeDownload,
                    2 => DownloadStage::RuntimeExtract,
                    3 => DownloadStage::ModelDownload,
                    _ => DownloadStage::Completed,
                };
                let dl = downloaded_atomic.load(Ordering::Relaxed);
                let tot_raw = total_atomic.load(Ordering::Relaxed);
                let tot = (tot_raw > 0).then_some(tot_raw);
                let finished = done_flag.load(Ordering::Acquire);

                if finished {
                    let outcome = result_slot
                        .lock()
                        .ok()
                        .and_then(|mut guard| guard.take())
                        .unwrap_or_else(|| {
                            Err("Model download ended without a result.".to_string())
                        });
                    let _ = this.update(cx, |this, cx| {
                        let ok = this.store.update(cx, |s, cx| {
                            let lang = s.prefs.lang;
                            match outcome {
                                Ok(()) => {
                                    s.prefs.ai_model_download_state = AiModelDownloadState::Idle;
                                    let meta = onnx_ai::preset_meta(preset);
                                    let msg = if let Some(backend) = backend {
                                        // A missing provider may already have produced a CPU result.
                                        for tab in &mut s.tabs {
                                            if let Some(cache) = &mut tab.authenticity_cache {
                                                cache.neural_config_key.clear();
                                            }
                                            if let Some(cache) = &mut tab.ai_detect_cache {
                                                cache.neural_config_key = None;
                                            }
                                        }
                                        match lang {
                                            Lang::Zh => format!("{} 运行库已安装", backend.label()),
                                            Lang::En => format!("{} runtime installed", backend.label()),
                                        }
                                    } else {
                                        match lang {
                                            Lang::Zh => {
                                                format!("ONNX 模型已就绪：{}，正在离线推理", meta.name)
                                            }
                                            Lang::En => {
                                                format!("ONNX model ready: {}, running inference", meta.name)
                                            }
                                        }
                                    };
                                    s.prefs.show_toast(ToastLevel::Success, msg);
                                    cx.notify();
                                    true
                                }
                                Err(err) => {
                                    s.prefs.ai_model_download_state =
                                        AiModelDownloadState::Error(err.clone());
                                    let msg = match lang {
                                        Lang::Zh => format!("ONNX 下载失败，{err}"),
                                        Lang::En => format!("ONNX download failed. {err}"),
                                    };
                                    s.prefs.show_toast(ToastLevel::Error, msg);
                                    cx.notify();
                                    false
                                }
                            }
                        });
                        if ok {
                            this.trigger_authenticity_onnx_inference(cx);
                        }
                    });
                    break;
                }

                let keep_going = this.update(cx, |this, cx| {
                    this.store.update(cx, |s, cx| {
                        if let AiModelDownloadState::Downloading {
                            stage: cur_stage,
                            downloaded_bytes,
                            total_bytes,
                            ..
                        } = &mut s.prefs.ai_model_download_state
                        {
                            if *cur_stage != stage
                                || *downloaded_bytes != dl
                                || *total_bytes != tot
                            {
                                *cur_stage = stage;
                                *downloaded_bytes = dl;
                                *total_bytes = tot;
                                cx.notify();
                            }
                            true
                        } else {
                            false
                        }
                    })
                });
                if !matches!(keep_going, Ok(true)) {
                    break;
                }
            }
        }));
    }

    /// Opens a native STA file picker for a custom local `.onnx` model, updates preferences,
    /// and triggers neural inference if runtime is installed.
    pub fn pick_custom_onnx_model_dialog(&mut self, cx: &mut Context<Self>) {
        let lang = self.store.read(cx).prefs.lang;
        let dialog_title = tr(lang, "选择本地 ONNX 模型文件", "Select Local ONNX Model").to_string();

        cx.spawn(async move |this, cx| {
            let picked = cx
                .background_executor()
                .spawn(async move {
                    std::thread::spawn(move || {
                        rfd::FileDialog::new()
                            .set_title(&dialog_title)
                            .add_filter("ONNX Model (*.onnx)", &["onnx"])
                            .pick_file()
                    })
                    .join()
                    .ok()
                    .flatten()
                })
                .await;

            if let Some(path) = picked {
                let _ = this.update(cx, |this, cx| {
                    this.store.update(cx, |s, cx| {
                        s.prefs.ai_model_preset = AiModelPreset::Custom;
                        s.prefs.ai_custom_model_path = Some(path);
                        s.persist_prefs();
                        cx.notify();
                    });
                    this.trigger_authenticity_onnx_inference(cx);
                });
            }
        })
        .detach();
    }

    /// Runs the Balanced Face-Aware + Local-Patch Multi-Model Ensemble across ALL locally cached
    /// runnable ONNX models on a background OS thread with live per-model progress polling.
    /// Automatically fetches the tiny 227 KB OpenCV YuNet face detector if missing (falling back
    /// cleanly to local-grid-only scanning when offline).
    pub fn trigger_multi_model_ensemble(&mut self, cx: &mut Context<Self>) {
        let job = self.store.update(cx, |s, cx| {
            if s.prefs.ai_model_download_state.is_downloading() {
                return None;
            }
            let lang = s.prefs.lang;
            let custom_path = s.prefs.ai_custom_model_path.clone();
            let options = s.prefs.ai_inference_options();
            let use_cn_mirror = s.prefs.ai_use_cn_mirror;

            let presets = onnx_ai::cached_runnable_presets(custom_path.as_deref());
            if presets.is_empty() {
                let msg = match lang {
                    Lang::Zh => "尚未下载任何离线模型，请先一键下载推荐组合或单个模型",
                    Lang::En => {
                        "No offline models downloaded yet. Download the recommended bundle or a single model first."
                    }
                };
                s.prefs.show_toast(ToastLevel::Warning, msg);
                cx.notify();
                return None;
            }
            if !onnx_ai::is_runtime_installed() {
                let msg = match lang {
                    Lang::Zh => "尚未安装 ONNX Runtime 推理引擎，请先一键下载推荐组合或单个模型",
                    Lang::En => {
                        "ONNX Runtime engine is not installed yet. Download the recommended bundle or a single model first."
                    }
                };
                s.prefs.show_toast(ToastLevel::Warning, msg);
                cx.notify();
                return None;
            }

            let _ = s.ensure_authenticity_report()?;
            let tab = s.active_tab_mut()?;
            let tab_id = tab.id;
            let (revision, already_running) = tab
                .authenticity_cache
                .as_ref()
                .map(|c| (c.revision, c.ensemble_running))?;
            if already_running {
                return None;
            }

            let decoded = tab.mod_decode.as_ref().map(|d| d.image.clone()).or_else(|| {
                tab.is_png()
                    .then(|| {
                        decode_document(&tab.doc, &tab.preview_options)
                            .ok()
                            .map(|d| d.image)
                    })
                    .flatten()
            })?;

            let initial_progress = if !onnx_ai::is_yunet_cached() {
                match lang {
                    Lang::Zh => "正在准备 OpenCV YuNet 人脸定位模型 (227 KB)…".to_string(),
                    Lang::En => "Preparing OpenCV YuNet face detector (227 KB)…".to_string(),
                }
            } else {
                let total = presets.len();
                let first_name = onnx_ai::preset_meta(presets[0]).name;
                match lang {
                    Lang::Zh => format!("正在复核 (1/{total})：{first_name}…"),
                    Lang::En => format!("Reviewing (1/{total}): {first_name}…"),
                }
            };

            if let Some(cache) = tab.authenticity_cache.as_mut() {
                cache.ensemble_running = true;
                cache.ensemble_error = None;
                cache.ensemble_progress_text = Some(initial_progress.clone());
            }
            cx.notify();

            Some((
                tab_id,
                revision,
                lang,
                decoded,
                presets,
                custom_path,
                options,
                use_cn_mirror,
                initial_progress,
            ))
        });

        let Some((
            tab_id,
            revision,
            lang,
            img_clone,
            presets,
            custom_path,
            options,
            use_cn_mirror,
            initial_progress,
        )) = job
        else {
            return;
        };

        let progress_slot = Arc::new(Mutex::new(Some(initial_progress)));
        let done_flag = Arc::new(AtomicBool::new(false));
        let result_slot =
            Arc::new(Mutex::new(None::<Result<onnx_ai::RawEnsembleRunOutput, String>>));

        let progress_bg = progress_slot.clone();
        let done_bg = done_flag.clone();
        let result_bg = result_slot.clone();
        std::thread::spawn(move || {
            let mut use_face_detector = onnx_ai::is_yunet_cached();
            if !use_face_detector {
                if let Ok(mut guard) = progress_bg.lock() {
                    *guard = Some(match lang {
                        Lang::Zh => "正在获取 OpenCV YuNet 人脸定位模型 (227 KB)…".to_string(),
                        Lang::En => "Fetching OpenCV YuNet face detector (227 KB)…".to_string(),
                    });
                }
                if onnx_ai::ensure_yunet_downloaded(use_cn_mirror, |_, _| {}).is_ok() {
                    use_face_detector = onnx_ai::is_yunet_cached();
                }
            }

            let outcome = onnx_ai::run_balanced_ensemble_inference(
                &img_clone,
                &presets,
                custom_path.as_deref(),
                options,
                use_face_detector,
                |step_idx, total, model_name| {
                    let text = if step_idx < total {
                        let cur = step_idx + 1;
                        match lang {
                            Lang::Zh => format!("正在复核 ({cur}/{total})：{model_name}…"),
                            Lang::En => format!("Reviewing ({cur}/{total}): {model_name}…"),
                        }
                    } else {
                        match lang {
                            Lang::Zh => "正在汇总多模型联合共识…".to_string(),
                            Lang::En => "Aggregating multi-model consensus…".to_string(),
                        }
                    };
                    if let Ok(mut guard) = progress_bg.lock() {
                        *guard = Some(text);
                    }
                },
            );

            if let Ok(mut guard) = result_bg.lock() {
                *guard = Some(outcome);
            }
            done_bg.store(true, Ordering::Release);
        });

        let store = self.store.clone();
        cx.spawn(async move |_this, cx| {
            let mut last_progress: Option<String> = None;
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(120))
                    .await;

                let latest_progress = progress_slot.lock().ok().and_then(|g| g.clone());
                let finished = done_flag.load(Ordering::Acquire);

                if finished {
                    let outcome = result_slot
                        .lock()
                        .ok()
                        .and_then(|mut guard| guard.take())
                        .unwrap_or_else(|| {
                            Err("Multi-model ensemble inference ended without a result.".to_string())
                        });
                    let _ = store.update(cx, |s, cx| {
                        let ui_lang = s.prefs.lang;
                        let still_matches = s
                            .tabs
                            .iter()
                            .find(|t| t.id == tab_id)
                            .and_then(|t| t.authenticity_cache.as_ref())
                            .is_some_and(|c| c.revision == revision);
                        if !still_matches {
                            return;
                        }
                        if s.prefs.ai_inference_options().backend != options.backend {
                            s.apply_authenticity_ensemble_error(tab_id, revision, match ui_lang {
                                Lang::Zh => "推理后端已切换，请重新运行联合复核。".into(),
                                Lang::En => "Backend changed. Run the ensemble again.".into(),
                            });
                            cx.notify();
                            return;
                        }
                        match outcome {
                            Ok(raw) => {
                                let ensemble = raw_ensemble_to_core_report(&raw);
                                let model_count = ensemble.model_entries.len();
                                s.apply_authenticity_ensemble_result(tab_id, revision, ensemble);
                                // Read the contextualized result, including capture metadata.
                                let Some(verdict) = s.tabs.iter().find(|t| t.id == tab_id)
                                    .and_then(|t| t.authenticity_cache.as_ref())
                                    .map(|c| c.report.ai_report.verdict)
                                else {
                                    return;
                                };
                                let toast_level = match verdict {
                                    AiVerdict::ConfirmedAi | AiVerdict::LikelyAi => ToastLevel::Warning,
                                    AiVerdict::Inconclusive | AiVerdict::Suspicious => ToastLevel::Info,
                                    AiVerdict::LikelyOrganic => ToastLevel::Success,
                                };
                                let toast_msg = match ui_lang {
                                    Lang::Zh => format!("{model_count} 个模型复核完成 · {}", verdict.label_zh()),
                                    Lang::En => format!("Review complete ({model_count} models) · {}", verdict.label_en()),
                                };
                                s.prefs.show_toast(toast_level, toast_msg);
                            }
                            Err(err) => {
                                s.apply_authenticity_ensemble_error(tab_id, revision, err.clone());
                                let toast_msg = match ui_lang {
                                    Lang::Zh => format!("多模型联合复核失败：{err}"),
                                    Lang::En => format!("Multi-model ensemble failed: {err}"),
                                };
                                s.prefs.show_toast(ToastLevel::Error, toast_msg);
                            }
                        }
                        cx.notify();
                    });
                    break;
                }

                let keep_going = store.update(cx, |s, cx| {
                    let active_same = s
                        .tabs
                        .iter()
                        .find(|t| t.id == tab_id)
                        .and_then(|t| t.authenticity_cache.as_ref())
                        .is_some_and(|c| c.revision == revision && c.ensemble_running);
                    if !active_same {
                        return false;
                    }
                    if latest_progress != last_progress {
                        last_progress = latest_progress.clone();
                        s.set_authenticity_ensemble_progress(tab_id, latest_progress);
                        cx.notify();
                    }
                    true
                });
                if !matches!(keep_going, Ok(true)) {
                    break;
                }
            }
        })
        .detach();
    }

    /// Streams the recommended balanced ensemble stack (ONNX Runtime + OpenCV YuNet 227 KB +
    /// Frontier + CommunityForensics + Deepfake v2) with live stage labels and
    /// progress polling, then automatically triggers `trigger_multi_model_ensemble`.
    pub fn start_recommended_ensemble_bundle_download(&mut self, cx: &mut Context<Self>) {
        let use_cn_mirror = {
            let store = self.store.read(cx);
            if store.prefs.ai_model_download_state.is_downloading() {
                return;
            }
            store.prefs.ai_use_cn_mirror
        };

        self.store.update(cx, |s, cx| {
            s.prefs.ai_model_download_state = AiModelDownloadState::Downloading {
                preset: AiModelPreset::Frontier2026Fp16,
                stage: DownloadStage::RuntimeProbe,
                downloaded_bytes: 0,
                total_bytes: None,
                stage_label_zh: Some("正在检查推理引擎与推荐模型缓存…".to_string()),
                stage_label_en: Some("Checking the runtime and cached models…".to_string()),
                is_ensemble_bundle: true,
            };
            cx.notify();
        });

        let progress_slot = Arc::new(Mutex::new(None::<onnx_ai::EnsembleBundleProgress>));
        let done_flag = Arc::new(AtomicBool::new(false));
        let result_slot = Arc::new(Mutex::new(None::<Result<(), String>>));

        let prog_bg = progress_slot.clone();
        let done_bg = done_flag.clone();
        let res_bg = result_slot.clone();
        std::thread::spawn(move || {
            let outcome = onnx_ai::download_recommended_ensemble_bundle(use_cn_mirror, |progress| {
                if let Ok(mut guard) = prog_bg.lock() {
                    *guard = Some(progress);
                }
            });
            if let Ok(mut guard) = res_bg.lock() {
                *guard = Some(outcome);
            }
            done_bg.store(true, Ordering::Release);
        });

        self._onnx_download_task = Some(cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(120))
                    .await;

                let latest = progress_slot.lock().ok().and_then(|g| g.clone());
                let finished = done_flag.load(Ordering::Acquire);

                if finished {
                    let outcome = result_slot
                        .lock()
                        .ok()
                        .and_then(|mut guard| guard.take())
                        .unwrap_or_else(|| {
                            Err("Recommended ensemble bundle download ended without a result."
                                .to_string())
                        });
                    let _ = this.update(cx, |this, cx| {
                        let ok = this.store.update(cx, |s, cx| {
                            let lang = s.prefs.lang;
                            match outcome {
                                Ok(()) => {
                                    s.prefs.ai_model_download_state = AiModelDownloadState::Idle;
                                    let msg = match lang {
                                        Lang::Zh => {
                                            "推荐模型已就绪，正在复核全图和人脸区域"
                                        }
                                        Lang::En => {
                                            "Recommended bundle ready. Reviewing the image and face regions."
                                        }
                                    };
                                    s.prefs.show_toast(ToastLevel::Success, msg);
                                    cx.notify();
                                    true
                                }
                                Err(err) => {
                                    s.prefs.ai_model_download_state =
                                        AiModelDownloadState::Error(err.clone());
                                    let msg = match lang {
                                        Lang::Zh => format!("下载推荐联合模型组失败：{err}"),
                                        Lang::En => {
                                            format!("Recommended ensemble bundle download failed: {err}")
                                        }
                                    };
                                    s.prefs.show_toast(ToastLevel::Error, msg);
                                    cx.notify();
                                    false
                                }
                            }
                        });
                        if ok {
                            this.trigger_multi_model_ensemble(cx);
                        }
                    });
                    break;
                }

                let keep_going = this.update(cx, |this, cx| {
                    this.store.update(cx, |s, cx| {
                        if let AiModelDownloadState::Downloading {
                            preset: cur_preset,
                            stage: cur_stage,
                            downloaded_bytes,
                            total_bytes,
                            stage_label_zh,
                            stage_label_en,
                            is_ensemble_bundle: true,
                        } = &mut s.prefs.ai_model_download_state
                        {
                            if let Some(p) = latest {
                                let (next_zh, next_en, next_preset) =
                                    format_ensemble_bundle_progress_labels(&p);
                                let next_zh = Some(next_zh);
                                let next_en = Some(next_en);
                                if *cur_preset != next_preset
                                    || *cur_stage != p.stage
                                    || *downloaded_bytes != p.item_downloaded_bytes
                                    || *total_bytes != p.item_total_bytes
                                    || *stage_label_zh != next_zh
                                    || *stage_label_en != next_en
                                {
                                    *cur_preset = next_preset;
                                    *cur_stage = p.stage;
                                    *downloaded_bytes = p.item_downloaded_bytes;
                                    *total_bytes = p.item_total_bytes;
                                    *stage_label_zh = next_zh;
                                    *stage_label_en = next_en;
                                    cx.notify();
                                }
                            }
                            true
                        } else {
                            false
                        }
                    })
                });
                if !matches!(keep_going, Ok(true)) {
                    break;
                }
            }
        }));
    }

    fn handle_key_down(
        &mut self,
        ev: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let key = ev.keystroke.key.as_str();
        let mods = ev.keystroke.modifiers;

        if mods.secondary() && !mods.alt {
            match key {
                "z" if mods.shift => {
                    self.redo(cx);
                    cx.stop_propagation();
                    return;
                }
                "z" => {
                    self.undo(cx);
                    cx.stop_propagation();
                    return;
                }
                "y" => {
                    self.redo(cx);
                    cx.stop_propagation();
                    return;
                }
                "o" => {
                    self.open_file_dialog(cx);
                    cx.stop_propagation();
                    return;
                }
                "s" if mods.shift => {
                    self.save_active_tab(true, cx);
                    cx.stop_propagation();
                    return;
                }
                "s" => {
                    self.save_active_tab(false, cx);
                    cx.stop_propagation();
                    return;
                }
                "w" => {
                    self.close_active_tab(window, cx);
                    cx.stop_propagation();
                    return;
                }
                "c" if mods.shift && !is_any_text_input_focused(window) => {
                    let changed = self.store.update(cx, |s, cx| {
                        if s.prefs.similarity_modal_open {
                            s.close_similarity_modal();
                            cx.notify();
                            true
                        } else if s.active_tab().is_some() && !s.show_welcome_overlay {
                            s.open_similarity_modal();
                            cx.notify();
                            true
                        } else {
                            false
                        }
                    });
                    if changed {
                        window.focus(&self.focus_handle);
                        cx.stop_propagation();
                        return;
                    }
                }
                "," => {
                    self.toggle_settings(window, cx);
                    cx.stop_propagation();
                    return;
                }
                "1" => {
                    self.select_rail_tab(ToolRailTab::Blocks, window, cx);
                    cx.stop_propagation();
                    return;
                }
                "2" => {
                    self.select_rail_tab(ToolRailTab::Privacy, window, cx);
                    cx.stop_propagation();
                    return;
                }
                "3" => {
                    self.select_rail_tab(ToolRailTab::Palette, window, cx);
                    cx.stop_propagation();
                    return;
                }
                "4" => {
                    self.select_rail_tab(ToolRailTab::Optimize, window, cx);
                    cx.stop_propagation();
                    return;
                }
                "5" => {
                    self.select_rail_tab(ToolRailTab::Forensics, window, cx);
                    cx.stop_propagation();
                    return;
                }
                "6" => {
                    self.select_rail_tab(ToolRailTab::AiDetect, window, cx);
                    cx.stop_propagation();
                    return;
                }
                "7" => {
                    self.select_rail_tab(ToolRailTab::Repair, window, cx);
                    cx.stop_propagation();
                    return;
                }
                _ => {}
            }
        }

        if !mods.modified() {
            match key {
                "space" if !ev.is_held && !is_any_text_input_focused(window) => {
                    let toggled = self.store.update(cx, |s, cx| {
                        if s.prefs.settings_open
                            || s.prefs.chunk_editor_modal.is_some()
                            || s.prefs.scanline_modal_open
                            || s.prefs.similarity_modal_open
                            || s.show_authenticity_modal
                            || s.show_welcome_overlay
                        {
                            return false;
                        }
                        if let Some(tab) = s.active_tab_mut() {
                            tab.hold_original = !tab.hold_original;
                            cx.notify();
                            true
                        } else {
                            false
                        }
                    });
                    if toggled {
                        cx.stop_propagation();
                    }
                }
                "escape" => {
                    let modal_closed = self.store.update(cx, |s, cx| {
                        if s.prefs.settings_open {
                            s.prefs.settings_open = false;
                            cx.notify();
                            true
                        } else if s.prefs.chunk_editor_modal.is_some() {
                            s.close_chunk_editor_modal();
                            if let Some(tab) = s.active_tab_mut() {
                                tab.clear_hover_preview();
                            }
                            cx.notify();
                            true
                        } else if s.prefs.scanline_modal_open {
                            s.close_scanline_modal();
                            cx.notify();
                            true
                        } else if s.prefs.similarity_modal_open {
                            s.close_similarity_modal();
                            cx.notify();
                            true
                        } else if s.show_authenticity_modal {
                            s.close_authenticity_modal();
                            cx.notify();
                            true
                        } else {
                            false
                        }
                    });
                    if modal_closed {
                        window.focus(&self.focus_handle);
                        cx.stop_propagation();
                        return;
                    }
                    if !is_any_text_input_focused(window) {
                        if self.dismiss_codes(cx) {
                            cx.stop_propagation();
                            return;
                        }
                        let dismissed = self.store.update(cx, |s, cx| {
                            if s.show_welcome_overlay && !s.tabs.is_empty() {
                                s.show_welcome_overlay = false;
                                cx.notify();
                                true
                            } else {
                                false
                            }
                        });
                        if dismissed {
                            cx.stop_propagation();
                        }
                    }
                }
                _ => {}
            }
        }
    }

    /// Renders the 56px far-left Calm Icon Rail organized into 3 semantic groups
    /// (`结构` / `图像` / `检测`), optional rose/amber/accent indicator dots, subtle 3px active
    /// left accent bar, and 2 bottom global controls (`Home` and `Settings`).
    #[allow(clippy::too_many_arguments)]
    fn render_icon_rail(
        &self,
        theme: &ThemeColors,
        lang: Lang,
        active_rail_tab: ToolRailTab,
        drawer_open: bool,
        welcome_visible: bool,
        settings_open: bool,
        has_update_badge: bool,
        has_tabs: bool,
        active_health: TabHealthStatus,
        active_ai_confirmed: bool,
        active_forensics_alert: bool,
        viewport_h: f32,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let compact_rail = viewport_h > 0.0 && viewport_h < 560.0;
        let btn_size = if compact_rail { 34.0 } else { 40.0 };
        let btn_radius = if compact_rail { 8.0 } else { 10.0 };
        let icon_size = if compact_rail { 16.0 } else { 18.0 };
        let settings_icon_size = if compact_rail { 18.0 } else { 20.0 };
        let section_gap = if compact_rail { 2.0 } else { 4.0 };
        let divider_my = if compact_rail { 2.0 } else { 4.0 };
        let bottom_gap = if compact_rail { 4.0 } else { 6.0 };
        let rail_py = if compact_rail { 6.0 } else { 8.0 };
        let indicator_h = if compact_rail { 18.0 } else { 22.0 };
        let bottom_indicator_h = if compact_rail { 16.0 } else { 20.0 };
        let dot_inset = if compact_rail { 4.0 } else { 6.0 };

        let rail_groups: &[(&str, &str, &[ToolRailTab])] = &[
            ("结构", "STR", ToolRailTab::STRUCTURE_TABS),
            ("图像", "IMG", ToolRailTab::IMAGE_TABS),
            ("检测", "LAB", ToolRailTab::ANALYSIS_TABS),
        ];

        let mut top_group = div()
            .flex()
            .flex_col()
            .items_center()
            .gap(px(2.0))
            .w_full();

        let mut btn_idx = 0usize;
        for (group_idx, &(group_zh, group_en, tabs)) in rail_groups.iter().enumerate() {
            if group_idx > 0 {
                top_group = top_group.child(
                    div()
                        .w(px(24.0))
                        .h(px(1.0))
                        .bg(theme.border)
                        .my(px(divider_my)),
                );
            }

            let mut section = div()
                .flex()
                .flex_col()
                .items_center()
                .gap(px(section_gap))
                .w_full()
                .child(
                    div()
                        .font(ui_font_semibold())
                        .text_size(px(9.0))
                        .line_height(px(12.0))
                        .text_color(theme.text_muted)
                        .child(tr(lang, group_zh, group_en)),
                );

            for &tab in tabs {
                let (icon_name, label_zh, label_en, shortcut) = rail_tab_meta(tab);
                let badge_dot = match tab {
                    ToolRailTab::Privacy if has_tabs && active_health.has_privacy => {
                        Some(theme.warning)
                    }
                    ToolRailTab::AiDetect if has_tabs && active_forensics_alert => {
                        Some(theme.danger)
                    }
                    ToolRailTab::AiDetect if has_tabs && active_ai_confirmed => Some(theme.accent),
                    ToolRailTab::Repair if has_tabs && active_health.is_damaged => {
                        Some(theme.danger)
                    }
                    _ => None,
                };
                let idx = btn_idx;
                btn_idx += 1;

                let is_active =
                    !welcome_visible && has_tabs && drawer_open && active_rail_tab == tab;
                let group_name: SharedString = format!("rail-btn-grp-{idx}").into();
                let tip_text: SharedString = tr(lang, label_zh, label_en).into();
                let tip_theme = *theme;

                let bg = if is_active {
                    theme.accent_soft
                } else {
                    theme.card_bg.opacity(0.0)
                };
                let border = if is_active {
                    theme.accent_border
                } else {
                    theme.card_bg.opacity(0.0)
                };
                let icon_color = if is_active {
                    theme.accent
                } else {
                    theme.text_secondary
                };
                let hover_bg = if is_active {
                    theme.accent_soft
                } else {
                    theme.surface_hover
                };
                let hover_icon_color = if is_active {
                    theme.accent
                } else {
                    theme.text_primary
                };

                let btn = div()
                    .id(("rail-tab-btn", idx))
                    .group(group_name.clone())
                    .relative()
                    .flex()
                    .items_center()
                    .justify_center()
                    .size(px(btn_size))
                    .rounded(px(btn_radius))
                    .bg(bg)
                    .border_1()
                    .border_color(border)
                    .cursor_pointer()
                    .hover(move |s| s.bg(hover_bg))
                    .tooltip(move |_window, cx| {
                        build_studio_tooltip(tip_text.clone(), Some(shortcut), &tip_theme, cx)
                    })
                    .on_click(cx.listener(move |this, _, window, cx| {
                        this.select_rail_tab(tab, window, cx);
                    }))
                    .child(
                        icon(icon_name, icon_size, icon_color)
                            .group_hover(group_name, move |s| s.text_color(hover_icon_color)),
                    )
                    .when_some(badge_dot, |el, dot_color| {
                        el.child(
                            div()
                                .absolute()
                                .top(px(dot_inset))
                                .right(px(dot_inset))
                                .size(px(7.0))
                                .rounded(px(RADIUS_PILL))
                                .bg(dot_color)
                                .border_1()
                                .border_color(theme.card_bg),
                        )
                    });

                let row = div()
                    .relative()
                    .flex()
                    .items_center()
                    .justify_center()
                    .w_full()
                    .when(is_active, |el| {
                        el.child(
                            div()
                                .absolute()
                                .left_0()
                                .w(px(3.0))
                                .h(px(indicator_h))
                                .rounded_r(px(3.0))
                                .bg(theme.accent),
                        )
                    })
                    .child(btn);

                section = section.child(row);
            }

            top_group = top_group.child(section);
        }

        // Bottom Global Controls: Home (`主页`) & Settings (`设置`, Ctrl+,)
        let tip_theme = *theme;

        let home_group: SharedString = "rail-home-grp".into();
        let home_bg = if welcome_visible {
            theme.accent_soft
        } else {
            theme.card_bg.opacity(0.0)
        };
        let home_border = if welcome_visible {
            theme.accent_border
        } else {
            theme.card_bg.opacity(0.0)
        };
        let home_icon_col = if welcome_visible {
            theme.accent
        } else {
            theme.text_secondary
        };
        let home_hover_bg = if welcome_visible {
            theme.accent_soft
        } else {
            theme.surface_hover
        };
        let home_hover_icon = if welcome_visible {
            theme.accent
        } else {
            theme.text_primary
        };
        let home_tip: SharedString = tr(lang, "主页", "Home").into();

        let home_row = div()
            .relative()
            .flex()
            .items_center()
            .justify_center()
            .w_full()
            .when(welcome_visible, |el| {
                el.child(
                    div()
                        .absolute()
                        .left_0()
                        .w(px(3.0))
                        .h(px(bottom_indicator_h))
                        .rounded_r(px(3.0))
                        .bg(theme.accent),
                )
            })
            .child(
                div()
                    .id("rail-btn-home")
                    .group(home_group.clone())
                    .flex()
                    .items_center()
                    .justify_center()
                    .size(px(btn_size))
                    .rounded(px(btn_radius))
                    .bg(home_bg)
                    .border_1()
                    .border_color(home_border)
                    .cursor_pointer()
                    .hover(move |s| s.bg(home_hover_bg))
                    .tooltip(move |_window, cx| {
                        build_studio_tooltip(home_tip.clone(), None, &tip_theme, cx)
                    })
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.toggle_welcome_overlay(window, cx);
                    }))
                    .child(
                        icon(IconName::Home, icon_size, home_icon_col)
                            .group_hover(home_group, move |s| s.text_color(home_hover_icon)),
                    ),
            );

        let settings_group: SharedString = "rail-settings-grp".into();
        let settings_bg = if settings_open {
            theme.accent_soft
        } else {
            theme.card_bg.opacity(0.0)
        };
        let settings_border = if settings_open {
            theme.accent_border
        } else {
            theme.card_bg.opacity(0.0)
        };
        let settings_icon_col = if settings_open {
            theme.accent
        } else {
            theme.text_secondary
        };
        let settings_hover_bg = if settings_open {
            theme.accent_soft
        } else {
            theme.surface_hover
        };
        let settings_hover_icon = if settings_open {
            theme.accent
        } else {
            theme.text_primary
        };
        let settings_tip: SharedString = tr(lang, "设置", "Settings").into();

        let settings_row = div()
            .relative()
            .flex()
            .items_center()
            .justify_center()
            .w_full()
            .when(settings_open, |el| {
                el.child(
                    div()
                        .absolute()
                        .left_0()
                        .w(px(3.0))
                        .h(px(bottom_indicator_h))
                        .rounded_r(px(3.0))
                        .bg(theme.accent),
                )
            })
            .child(
                div()
                    .id("rail-btn-settings")
                    .group(settings_group.clone())
                    .relative()
                    .flex()
                    .items_center()
                    .justify_center()
                    .size(px(btn_size))
                    .rounded(px(btn_radius))
                    .bg(settings_bg)
                    .border_1()
                    .border_color(settings_border)
                    .cursor_pointer()
                    .hover(move |s| s.bg(settings_hover_bg))
                    .tooltip(move |_window, cx| {
                        build_studio_tooltip(settings_tip.clone(), Some("Ctrl+,"), &tip_theme, cx)
                    })
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.toggle_settings(window, cx);
                    }))
                    .child(
                        icon(IconName::Settings, settings_icon_size, settings_icon_col)
                            .group_hover(settings_group, move |s| {
                                s.text_color(settings_hover_icon)
                            }),
                    )
                    .when(has_update_badge, |el| {
                        el.child(
                            div()
                                .absolute()
                                .top(px(dot_inset))
                                .right(px(dot_inset))
                                .size(px(7.0))
                                .rounded(px(RADIUS_PILL))
                                .bg(theme.success)
                                .border_1()
                                .border_color(theme.card_bg),
                        )
                    }),
            );

        let bottom_group = div()
            .flex()
            .flex_col()
            .items_center()
            .gap(px(bottom_gap))
            .w_full()
            .child(
                div()
                    .w(px(24.0))
                    .h(px(1.0))
                    .bg(theme.border)
                    .mb(px(divider_my)),
            )
            .child(home_row)
            .child(settings_row);

        div()
            .id("v2-icon-rail")
            .w(px(56.0))
            .h_full()
            .flex_shrink_0()
            .overflow_hidden()
            .bg(theme.card_bg)
            .border_r_1()
            .border_color(theme.border)
            .py(px(rail_py))
            .flex()
            .flex_col()
            .items_center()
            .child(top_group)
            .child(div().flex_1())
            .child(bottom_group)
    }
}

fn rail_tab_meta(tab: ToolRailTab) -> (IconName, &'static str, &'static str, &'static str) {
    match tab {
        ToolRailTab::Blocks => (IconName::Layers, "块管理", "Chunks", "Ctrl+1"),
        ToolRailTab::Privacy => (IconName::Shield, "元数据与隐私", "Metadata", "Ctrl+2"),
        ToolRailTab::Palette => (IconName::Palette, "色彩与调色板", "Palette", "Ctrl+3"),
        ToolRailTab::Optimize => (IconName::Sparkles, "优化与动图", "Optimize & APNG", "Ctrl+4"),
        ToolRailTab::Forensics => (IconName::Scan, "深度分析", "Deep Analysis", "Ctrl+5"),
        ToolRailTab::AiDetect => (
            IconName::Cpu,
            ToolRailTab::AiDetect.tooltip_zh(),
            ToolRailTab::AiDetect.tooltip_en(),
            "Ctrl+6",
        ),
        ToolRailTab::Repair => (IconName::Wrench, "智能修复", "Smart Repair", "Ctrl+7"),
    }
}

impl Render for LovelyPngApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        // CRITICAL: Drain any queued stale GPU textures on the active window to prevent VRAM leaks.
        self.store.update(cx, |s, _| {
            s.drain_all_stale_images(window);
        });

        // Automatically clear external-drag banner whenever GPUI has no active drag.
        if self.is_dragging_external && !cx.has_active_drag() {
            self.is_dragging_external = false;
        }

        // Refresh lightweight per-tab damage & privacy cache (only recomputes on render_revision changes).
        {
            let store = self.store.read(cx);
            self.refresh_tab_health_cache(store);
        }

        let (
            theme,
            lang,
            mode,
            active_rail_tab,
            drawer_open,
            settings_open,
            chunk_editor_open,
            scanline_modal_open,
            similarity_modal_open,
            authenticity_modal_open,
            has_update_badge,
            has_tabs,
            active_tab_id,
            active_ai_confirmed,
            active_forensics_alert,
            show_welcome,
            mode_seq,
            toast,
        ) = {
            let store = self.store.read(cx);
            let active_tab = store.active_tab();
            let auth_verdict = active_tab
                .and_then(|t| t.authenticity_cache.as_ref())
                .map(|c| c.report.verdict);
            let ai_confirmed = auth_verdict == Some(AuthenticityVerdict::AiGeneratedConfirmed)
                || active_tab
                    .and_then(|t| t.ai_detect_cache.as_ref())
                    .is_some_and(|c| c.report.verdict == AiVerdict::ConfirmedAi);
            let forensics_alert =
                auth_verdict == Some(AuthenticityVerdict::TamperedOrContradictory);
            (
                store.prefs.theme_colors(),
                store.prefs.lang,
                store.prefs.workspace_mode,
                store.prefs.active_rail_tab,
                store.prefs.drawer_open,
                store.prefs.settings_open,
                store.prefs.chunk_editor_modal.is_some(),
                store.prefs.scanline_modal_open,
                store.prefs.similarity_modal_open,
                store.show_authenticity_modal,
                store.prefs.update_state.has_actionable_update(),
                !store.tabs.is_empty(),
                active_tab.map(|t| t.id),
                ai_confirmed,
                forensics_alert,
                store.show_welcome_overlay,
                store.mode_transition_seq,
                store.prefs.toast.clone(),
            )
        };

        // Prevent dangling focus on an unmounted `BentoTextInput` whenever the active panel,
        // drawer visibility, modal state, tab, or welcome gallery changes.
        let similarity_just_closed = self.last_similarity_modal_open && !similarity_modal_open;
        let authenticity_just_closed =
            self.last_authenticity_modal_open && !authenticity_modal_open;
        let modal_closed = (self.last_chunk_editor_open && !chunk_editor_open)
            || (self.last_scanline_modal_open && !scanline_modal_open)
            || similarity_just_closed
            || authenticity_just_closed;
        if mode != self.last_workspace_mode
            || active_tab_id != self.last_active_tab_id
            || show_welcome != self.last_show_welcome
            || active_rail_tab != self.last_rail_tab
            || drawer_open != self.last_drawer_open
            || modal_closed
        {
            self.last_workspace_mode = mode;
            self.last_active_tab_id = active_tab_id;
            self.last_show_welcome = show_welcome;
            self.last_rail_tab = active_rail_tab;
            self.last_drawer_open = drawer_open;
            window.focus(&self.focus_handle);
        }
        self.last_chunk_editor_open = chunk_editor_open;
        self.last_scanline_modal_open = scanline_modal_open;
        self.last_similarity_modal_open = similarity_modal_open;
        self.last_authenticity_modal_open = authenticity_modal_open;

        let welcome_visible = show_welcome || !has_tabs;
        let active_health = active_tab_id
            .map(|id| self.tab_health(id))
            .unwrap_or_default();

        let viewport = window.viewport_size();
        let viewport_w = f32::from(viewport.width);
        let viewport_h = f32::from(viewport.height);
        let drawer_w = if viewport_w > 0.0 && viewport_w < 1220.0 {
            296.0
        } else {
            316.0
        };

        let codes_overlay = self.render_codes(&theme, lang, viewport_h, cx);
        let topbar = render_topbar(self, window, cx);
        let icon_rail = self.render_icon_rail(
            &theme,
            lang,
            active_rail_tab,
            drawer_open,
            welcome_visible,
            settings_open,
            has_update_badge,
            has_tabs,
            active_health,
            active_ai_confirmed,
            active_forensics_alert,
            viewport_h,
            cx,
        );

        let show_drawer = !welcome_visible && has_tabs && drawer_open;
        let drawer_el = if show_drawer {
            let inner = match active_rail_tab {
                ToolRailTab::Blocks
                | ToolRailTab::Palette
                | ToolRailTab::Optimize
                | ToolRailTab::Privacy => self.easy_mode.clone().into_any_element(),
                ToolRailTab::Forensics | ToolRailTab::AiDetect | ToolRailTab::Repair => {
                    self.expert_inspector.clone().into_any_element()
                }
            };

            let drawer_box = div()
                .w(px(drawer_w))
                .h_full()
                .bg(theme.card_bg)
                .border_r_1()
                .border_color(theme.border)
                .flex_shrink_0()
                .overflow_hidden()
                .child(inner);

            if mode_seq > 0 {
                Some(
                    drawer_box
                        .with_animation(
                            ElementId::NamedInteger("v2_drawer_fade".into(), mode_seq),
                            Animation::new(Duration::from_millis(180))
                                .with_easing(ease_out_quint()),
                            |el, delta| el.opacity(0.45 + 0.55 * delta),
                        )
                        .into_any_element(),
                )
            } else {
                Some(drawer_box.into_any_element())
            }
        } else {
            None
        };

        let right_stage = div()
            .flex_1()
            .min_w_0()
            .h_full()
            .overflow_hidden()
            .child(if welcome_visible {
                render_welcome_view(self, window, cx).into_any_element()
            } else {
                self.canvas.clone().into_any_element()
            });

        let is_maximized = window.is_maximized();
        let drop_accent = theme.accent;
        let outer_frame_border = if theme.is_dark {
            theme.border
        } else {
            theme.border_strong.opacity(0.68)
        };

        // Keep `.track_focus(&self.focus_handle)` on the workspace stage below `topbar` rather
        // than on this root shell: in gpui 0.2.2, `track_focus` calls `window.prevent_default()`
        // on bubble-phase `MouseDownEvent`, which would otherwise cause Windows
        // `handle_nc_mouse_down_msg` to swallow `HTCAPTION` drags and `HTMIN/MAX/CLOSE` clicks.
        // Keeping `.on_key_down(...)` on the root shell still receives every bubbled shortcut.
        let mut root = div()
            .relative()
            .flex()
            .flex_col()
            .size_full()
            .bg(theme.canvas_bg)
            .text_color(theme.text_primary)
            .font(ui_font())
            .overflow_hidden();

        if self.is_dragging_external {
            root = root.border_2().border_color(drop_accent);
        } else if !is_maximized {
            root = root.border_1().border_color(outer_frame_border);
        }

        root.on_key_down(cx.listener(Self::handle_key_down))
            .drag_over::<ExternalPaths>(move |s, _paths, _, _| {
                s.border_2().border_color(drop_accent)
            })
            .on_drag_move::<ExternalPaths>(cx.listener(
                |this, _ev: &DragMoveEvent<ExternalPaths>, _window, cx| {
                    if !this.is_dragging_external {
                        this.is_dragging_external = true;
                        cx.notify();
                    }
                },
            ))
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _window, cx| {
                this.is_dragging_external = false;
                this.open_files_from_paths(paths.paths().to_vec(), cx);
            }))
            .child(topbar)
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .relative()
                    .flex()
                    .flex_row()
                    .overflow_hidden()
                    .track_focus(&self.focus_handle)
                    .child(icon_rail)
                    .when_some(drawer_el, |el, drawer| el.child(drawer))
                    .child(right_stage)
                    .when_some(codes_overlay, |el, overlay| el.child(overlay)),
            )
            // Subtle floating OS file-drop banner when dragging external files over the window
            .when(
                self.is_dragging_external && !similarity_modal_open && !authenticity_modal_open,
                |root| {
                root.child(
                    div()
                        .absolute()
                        .top(px(56.0))
                        .left_0()
                        .right_0()
                        .flex()
                        .justify_center()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(10.0))
                                .px(px(20.0))
                                .py(px(10.0))
                                .rounded(px(RADIUS_CARD))
                                .bg(theme.card_bg)
                                .border_2()
                                .border_color(theme.accent)
                                .shadow(theme.floating_shadow())
                                .child(
                                    div()
                                        .size(px(9.0))
                                        .rounded(px(RADIUS_PILL))
                                        .bg(theme.accent),
                                )
                                .child(
                                    div()
                                        .font(ui_font_semibold())
                                        .text_sm()
                                        .text_color(theme.text_primary)
                                        .child(tr(
                                            lang,
                                            "松开鼠标即可在新标签页打开图片（PNG / JPG / WebP / BMP / GIF / TIFF）",
                                            "Release to open images in new tabs (PNG / JPG / WebP / BMP / GIF / TIFF)",
                                        )),
                                ),
                        ),
                )
            })
            // Native V2 Settings (`设置`), Chunk Editor, Scanline, and Similarity modal overlays
            .when(settings_open, |root| {
                root.child(render_settings_modal(self, window, cx))
            })
            .when(chunk_editor_open, |root| {
                root.child(self.chunk_editor_modal.clone())
            })
            .when(scanline_modal_open, |root| {
                root.child(self.scanline_modal.clone())
            })
            // Keep mounted on the closing frame too so `SimilarityModalView::render` releases
            // cached preview GPU textures via `window.drop_image(...)`.
            .when(similarity_modal_open || similarity_just_closed, |root| {
                root.child(self.similarity_modal.clone())
            })
            .when(authenticity_modal_open || authenticity_just_closed, |root| {
                root.child(self.authenticity_modal.clone())
            })
            // Floating Toast Overlay (top-right below titlebar, collision-free with canvas bottom pill)
            .when_some(toast, |root, toast_msg| {
                let toast_id = toast_msg.id;
                let on_dismiss = cx.listener(move |this, _, _window, cx| {
                    this.dismiss_toast(toast_id, cx);
                });
                root.child(
                    div()
                        .absolute()
                        .top(px(54.0))
                        .left(px(72.0))
                        .right(px(16.0))
                        .flex()
                        .justify_end()
                        .child(render_toast(&toast_msg, &theme, Some(on_dismiss))),
                )
            })
    }
}

enum OpenBytesOutcome {
    Opened,
    RescuedByRawRepair(usize),
}

fn open_bytes_with_raw_rescue(
    store: &mut AppStore,
    title: String,
    path: Option<PathBuf>,
    bytes: &[u8],
) -> Result<OpenBytesOutcome, String> {
    let fmt = detect_image_format(bytes, path.as_deref());
    match store.open_any_image_bytes(title.clone(), path.clone(), bytes) {
        Ok(_) => Ok(OpenBytesOutcome::Opened),
        Err(orig_err) => {
            let maybe_damaged_png = fmt == ImageSourceFormat::Png
                || bytes.starts_with(&PNG_SIGNATURE)
                || bytes.windows(4).take(1024).any(|w| w == b"\x89PNG");
            if maybe_damaged_png {
                if let Ok((recovered_doc, actions)) = repair_raw_file_bytes(bytes) {
                    let file_ctx = match path.as_deref() {
                        Some(p) => file_context_from_path(p, Some(bytes.len() as u64)),
                        None => FileContextHint {
                            file_name: Some(title.clone()),
                            file_size: Some(bytes.len() as u64),
                            os_created_utc: None,
                            os_modified_utc: None,
                        },
                    };
                    let idx = store.open_document(title, path, false, recovered_doc);
                    if let Some(tab) = store.tabs.get_mut(idx) {
                        tab.raw_source_bytes = Some(bytes.to_vec());
                        tab.file_context = file_ctx;
                    }
                    return Ok(OpenBytesOutcome::RescuedByRawRepair(actions.len()));
                }
            }
            Err(orig_err)
        }
    }
}

fn load_embedded_logo_image() -> Arc<RenderImage> {
    const LOGO_PNG_BYTES: &[u8] = include_bytes!("../assets/logo_128.png");
    match image::load_from_memory(LOGO_PNG_BYTES) {
        Ok(decoded) => {
            let rgba = decoded.to_rgba8();
            let buf = RgbaImageBuffer {
                width: rgba.width(),
                height: rgba.height(),
                pixels: rgba.into_raw(),
            };
            rgba_to_render_image(&buf)
        }
        Err(_) => rgba_to_render_image(&RgbaImageBuffer::new_transparent(1, 1)),
    }
}

fn build_sample_thumbnails() -> Vec<(String, Arc<RenderImage>)> {
    let mut thumbs = Vec::new();
    let opts = PreviewOptions::default();

    for preset in list_sample_presets() {
        if let Ok(doc) = generate_sample_png(preset.id) {
            if let Ok(decoded) = decode_document(&doc, &opts) {
                let small = make_preview_thumbnail(&decoded.image, 188);
                let handle = rgba_to_render_image(&small);
                thumbs.push((preset.id.to_string(), handle));
            }
        }
    }

    thumbs
}

fn is_png_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("png") || ext.eq_ignore_ascii_case("apng"))
}

fn is_supported_image_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "png" | "apng" | "jpg" | "jpeg" | "jpe" | "jfif" | "webp" | "bmp" | "dib" | "gif"
                    | "tif" | "tiff"
            )
        })
}

fn ensure_png_extension(path: PathBuf) -> PathBuf {
    if is_png_extension(&path) {
        path
    } else if path.extension().is_none() {
        path.with_extension("png")
    } else {
        path
    }
}

fn ensure_file_extension(path: PathBuf, default_ext: &str, allowed: &[&str]) -> PathBuf {
    let matches_allowed = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| allowed.iter().any(|a| ext.eq_ignore_ascii_case(a)));
    if matches_allowed {
        path
    } else if path.extension().is_none() {
        path.with_extension(default_ext)
    } else {
        path
    }
}

fn sanitize_report_export_filename(title: &str, ext: &str) -> String {
    let trimmed = title.trim();
    let lower = trimmed.to_ascii_lowercase();
    let known_exts = [
        ".png", ".apng", ".jpeg", ".jpg", ".webp", ".bmp", ".gif", ".tiff", ".tif",
    ];
    let stem = known_exts
        .iter()
        .find_map(|e| lower.strip_suffix(e).map(|s| &trimmed[..s.len()]))
        .unwrap_or(trimmed);
    let cleaned: String = stem
        .chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' => '_',
            other if other.is_whitespace() => '_',
            other => other,
        })
        .collect();
    let base = cleaned.trim_matches(|c| c == '_' || c == '.');
    if base.is_empty() {
        format!("authenticity_report.{ext}")
    } else {
        format!("{base}_authenticity_report.{ext}")
    }
}

fn sanitize_suggested_filename(title: &str) -> String {
    let cleaned: String = title
        .chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' => '_',
            other => other,
        })
        .collect();
    let trimmed = cleaned.trim();
    let base = if trimmed.is_empty() {
        "lovely_output"
    } else {
        trimmed
    };
    let lower = base.to_ascii_lowercase();
    if lower.ends_with(".png") || lower.ends_with(".apng") {
        base.to_string()
    } else {
        format!("{base}.png")
    }
}

fn format_ensemble_bundle_progress_labels(
    p: &onnx_ai::EnsembleBundleProgress,
) -> (String, String, AiModelPreset) {
    let total = p.total_steps.max(1);
    let step_num = (p.step_index + 1).min(total);
    let active_preset = match p.step_index {
        2 => AiModelPreset::Frontier2026Fp16,
        3 => AiModelPreset::DeepfakeV2Int8,
        _ => AiModelPreset::Frontier2026Fp16,
    };
    let (zh, en) = match p.stage {
        DownloadStage::RuntimeProbe => (
            format!("推荐组合 ({step_num}/{total})：正在探测 {}…", p.item_label_zh),
            format!(
                "Recommended Bundle ({step_num}/{total}): Probing {}…",
                p.item_label_en
            ),
        ),
        DownloadStage::RuntimeExtract => (
            format!("推荐组合 ({step_num}/{total})：正在解压 {}…", p.item_label_zh),
            format!(
                "Recommended Bundle ({step_num}/{total}): Extracting {}…",
                p.item_label_en
            ),
        ),
        DownloadStage::Completed => (
            format!("推荐组合 ({total}/{total})：{}", p.item_label_zh),
            format!("Recommended Bundle ({total}/{total}): {}", p.item_label_en),
        ),
        DownloadStage::RuntimeDownload | DownloadStage::ModelDownload => (
            format!("推荐组合 ({step_num}/{total})：正在下载 {}…", p.item_label_zh),
            format!(
                "Recommended Bundle ({step_num}/{total}): Downloading {}…",
                p.item_label_en
            ),
        ),
    };
    (zh, en, active_preset)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rail_tab_meta_shortcuts_match_visual_order_ctrl_1_to_7() {
        let visual_tabs: Vec<ToolRailTab> = ToolRailTab::STRUCTURE_TABS
            .iter()
            .chain(ToolRailTab::IMAGE_TABS.iter())
            .chain(ToolRailTab::ANALYSIS_TABS.iter())
            .copied()
            .collect();

        assert_eq!(
            visual_tabs,
            vec![
                ToolRailTab::Blocks,
                ToolRailTab::Privacy,
                ToolRailTab::Palette,
                ToolRailTab::Optimize,
                ToolRailTab::Forensics,
                ToolRailTab::AiDetect,
                ToolRailTab::Repair,
            ]
        );

        for (idx, tab) in visual_tabs.iter().enumerate() {
            let (icon_name, zh, en, shortcut) = rail_tab_meta(*tab);
            assert_eq!(shortcut, format!("Ctrl+{}", idx + 1));
            assert!(!zh.contains('!') && !zh.contains('！'));
            assert!(!en.contains('!') && !en.contains('！'));
            if *tab == ToolRailTab::AiDetect {
                assert_eq!(icon_name, IconName::Cpu);
                assert_eq!(zh, "真伪取证 · AI 识别 · 溯源分析");
                assert_eq!(tab.label_zh(), "真伪取证");
                assert_eq!(tab.label_en(), "Forensics");
            }
        }
    }

    #[test]
    fn sanitize_report_export_filename_strips_image_ext_and_adds_target_ext() {
        assert_eq!(
            sanitize_report_export_filename("sample_photo.jpg", "html"),
            "sample_photo_authenticity_report.html"
        );
        assert_eq!(
            sanitize_report_export_filename("disguised.png", "json"),
            "disguised_authenticity_report.json"
        );
        assert_eq!(
            sanitize_report_export_filename("   ", "html"),
            "authenticity_report.html"
        );
    }

    #[test]
    fn supported_image_extensions_cover_all_multiformat_targets() {
        for ext in [
            "png", "PNG", "apng", "jpg", "JPG", "jpeg", "JPEG", "webp", "WEBP", "bmp", "gif",
            "tif", "tiff",
        ] {
            let p = PathBuf::from(format!("sample.{ext}"));
            assert!(
                is_supported_image_extension(&p),
                "expected extension .{ext} to be supported"
            );
        }
        for ext in ["txt", "pdf", "zip", "rs"] {
            let p = PathBuf::from(format!("file.{ext}"));
            assert!(
                !is_supported_image_extension(&p),
                "expected extension .{ext} to be rejected"
            );
        }
    }

    #[test]
    fn open_bytes_with_raw_rescue_routes_jpeg_and_png_cleanly() {
        let mut store = AppStore::new();

        // 1. Encode a tiny 4x4 JPEG in memory and verify it opens as a generic inspection tab.
        let mut jpeg_bytes = Vec::new();
        let img = image::RgbImage::from_pixel(4, 4, image::Rgb([42, 128, 220]));
        let mut cursor = std::io::Cursor::new(&mut jpeg_bytes);
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut cursor, image::ImageFormat::Jpeg)
            .expect("encode test jpeg");

        let outcome = open_bytes_with_raw_rescue(
            &mut store,
            "photo.jpg".to_string(),
            Some(PathBuf::from("photo.jpg")),
            &jpeg_bytes,
        )
        .expect("open jpeg via multi-format route");
        assert!(matches!(outcome, OpenBytesOutcome::Opened));
        assert_eq!(store.tabs.len(), 1);
        assert_eq!(store.tabs[0].source_format, ImageSourceFormat::Jpeg);
        assert!(!store.tabs[0].is_png());
        assert_eq!(store.prefs.active_rail_tab, ToolRailTab::AiDetect);
        assert!(store.prefs.drawer_open);

        // 2. Convert that JPEG tab into a lossless PNG tab and verify editable PNG state.
        let new_idx = store
            .convert_active_tab_to_png()
            .expect("convert active jpeg tab to png");
        assert_eq!(new_idx, 1);
        assert!(store.tabs[1].is_png());
        assert_eq!(store.tabs[1].source_format, ImageSourceFormat::Png);
        assert_eq!(store.prefs.active_rail_tab, ToolRailTab::Blocks);

        // 3. Verify tab format badge mapping for all formats.
        use crate::views::topbar::tab_format_badge_label;
        assert_eq!(tab_format_badge_label(ImageSourceFormat::Png), None);
        assert_eq!(tab_format_badge_label(ImageSourceFormat::Jpeg), Some("JPG"));
        assert_eq!(
            tab_format_badge_label(ImageSourceFormat::Webp),
            Some("WEBP")
        );
        assert_eq!(tab_format_badge_label(ImageSourceFormat::Bmp), Some("BMP"));
        assert_eq!(tab_format_badge_label(ImageSourceFormat::Gif), Some("GIF"));
        assert_eq!(
            tab_format_badge_label(ImageSourceFormat::Tiff),
            Some("TIFF")
        );
        assert_eq!(
            tab_format_badge_label(ImageSourceFormat::Other),
            Some("IMG")
        );
    }

    #[test]
    fn ensemble_bundle_progress_labels_format_cleanly_without_exclamations() {
        let p = onnx_ai::EnsembleBundleProgress {
            step_index: 2,
            total_steps: 4,
            item_label_zh: "Frontier 2026 FLUX.2 (FP16 · 42 MB)",
            item_label_en: "Frontier 2026 FLUX.2 (FP16 · 42 MB)",
            stage: DownloadStage::ModelDownload,
            item_downloaded_bytes: 12_000_000,
            item_total_bytes: Some(43_778_110),
        };
        let (zh, en, preset) = format_ensemble_bundle_progress_labels(&p);
        assert_eq!(preset, AiModelPreset::Frontier2026Fp16);
        assert!(zh.contains("推荐组合 (3/4)"));
        assert!(zh.contains("Frontier 2026 FLUX.2"));
        assert!(en.contains("Recommended Bundle (3/4)"));
        assert!(!zh.contains('!') && !zh.contains('！'));
        assert!(!en.contains('!') && !en.contains('！'));
    }
}
