use gpui::prelude::*;
use gpui::{
    Context, Div, ElementId, MouseButton, ObjectFit, SharedString, Stateful, Window, div, img, px,
    relative,
};
use lovely_png_core::EditSafetyMode;

use crate::app::{LovelyPngApp, build_studio_tooltip};
use crate::components::{
    ButtonVariant, IconName, compact_button_with_icon, icon, icon_only_button, pill_badge,
    segmented_pill_container, segmented_pill_item,
};
use crate::i18n::{Lang, format_bytes, tr};
use crate::state::UpdateState;
use crate::theme::{
    RADIUS_CARD, RADIUS_PILL, ThemeColors, ThemeMode, hexa_hsla, mono_font, ui_font_medium,
    ui_font_semibold,
};
use crate::updater::{
    CURRENT_VERSION, GITHUB_OWNER, GITHUB_REPO, GITHUB_RELEASES_URL, GITHUB_REPO_URL,
    settings_file_path,
};

fn format_bytes_u64(bytes: u64) -> String {
    format_bytes(bytes.min(usize::MAX as u64) as usize)
}

fn format_published_date(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    if trimmed.len() >= 10 && trimmed.is_char_boundary(10) {
        Some(&trimmed[..10])
    } else {
        None
    }
}

fn truncate_release_notes(raw: &str, max_chars: usize) -> String {
    let normalized = raw.replace("\r\n", "\n");
    let trimmed = normalized.trim();
    if trimmed.chars().count() <= max_chars {
        trimmed.to_string()
    } else {
        let mut out: String = trimmed.chars().take(max_chars).collect();
        out.push_str("...");
        out
    }
}

fn render_section_heading(title: impl Into<SharedString>, theme: &ThemeColors) -> Div {
    div()
        .font(ui_font_medium())
        .text_size(px(12.0))
        .line_height(px(16.0))
        .text_color(theme.text_secondary)
        .child(title.into())
}

fn render_toggle_row(
    id: impl Into<ElementId>,
    title: impl Into<SharedString>,
    subtitle: impl Into<SharedString>,
    checked: bool,
    theme: &ThemeColors,
) -> Stateful<Div> {
    let hover_bg = theme.surface_hover;
    let switch_bg = if checked {
        theme.accent
    } else {
        theme.track_bg
    };

    let mut switch_track = div()
        .flex()
        .items_center()
        .w(px(36.0))
        .h(px(20.0))
        .px(px(3.0))
        .rounded(px(RADIUS_PILL))
        .bg(switch_bg)
        .flex_shrink_0();
    switch_track = if checked {
        switch_track.justify_end()
    } else {
        switch_track.justify_start()
    };
    let switch_track = switch_track.child(
        div()
            .size(px(14.0))
            .rounded(px(RADIUS_PILL))
            .bg(theme.thumb_bg)
            .shadow(theme.chip_shadow()),
    );

    div()
        .id(id.into())
        .flex()
        .items_center()
        .justify_between()
        .gap(px(12.0))
        .w_full()
        .px(px(10.0))
        .py(px(8.0))
        .rounded(px(10.0))
        .cursor_pointer()
        .hover(move |s| s.bg(hover_bg))
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(2.0))
                .flex_1()
                .min_w_0()
                .child(
                    div()
                        .font(ui_font_medium())
                        .text_size(px(13.0))
                        .line_height(px(18.0))
                        .text_color(theme.text_primary)
                        .child(title.into()),
                )
                .child(
                    div()
                        .text_xs()
                        .line_height(px(16.0))
                        .text_color(theme.text_muted)
                        .child(subtitle.into()),
                ),
        )
        .child(switch_track)
}

fn render_pref_row(
    title: impl Into<SharedString>,
    subtitle: impl Into<SharedString>,
    control: impl IntoElement,
    theme: &ThemeColors,
) -> Div {
    div()
        .flex()
        .items_center()
        .justify_between()
        .gap(px(12.0))
        .w_full()
        .py(px(6.0))
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(2.0))
                .flex_1()
                .min_w_0()
                .child(
                    div()
                        .font(ui_font_medium())
                        .text_size(px(13.0))
                        .line_height(px(18.0))
                        .text_color(theme.text_primary)
                        .child(title.into()),
                )
                .child(
                    div()
                        .text_xs()
                        .line_height(px(16.0))
                        .text_color(theme.text_muted)
                        .child(subtitle.into()),
                ),
        )
        .child(control)
}

fn render_update_status_inset(
    update_state: &UpdateState,
    lang: Lang,
    theme: &ThemeColors,
    cx: &mut Context<LovelyPngApp>,
) -> Div {
    let inset = div()
        .flex()
        .flex_col()
        .gap(px(8.0))
        .w_full()
        .min_w_0()
        .p(px(12.0))
        .rounded(px(12.0))
        .bg(theme.subcard_bg)
        .border_1()
        .border_color(theme.border_subtle);

    match update_state {
        UpdateState::Idle => inset.child(
            div()
                .flex()
                .items_center()
                .gap(px(8.0))
                .w_full()
                .min_w_0()
                .child(icon(IconName::Info, 15.0, theme.text_muted))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .text_xs()
                        .line_height(px(17.0))
                        .text_color(theme.text_secondary)
                        .child(tr(
                            lang,
                            "点击「检查更新」查询 GitHub 最新发布版本。",
                            "Click Check Updates to query the latest GitHub Release.",
                        )),
                ),
        ),
        UpdateState::Checking => inset.child(
            div()
                .flex()
                .items_center()
                .gap(px(8.0))
                .w_full()
                .min_w_0()
                .child(icon(IconName::RefreshCw, 15.0, theme.accent))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .font(ui_font_medium())
                        .text_xs()
                        .line_height(px(17.0))
                        .text_color(theme.text_primary)
                        .child(tr(
                            lang,
                            "正在连接 GitHub 检查最新版本...",
                            "Checking GitHub Releases for updates...",
                        )),
                ),
        ),
        UpdateState::UpToDate { current, release } => {
            let date_suffix = format_published_date(&release.published_at)
                .map(|d| format!(" · {d}"))
                .unwrap_or_default();
            let detail = match lang {
                Lang::Zh => format!(
                    "当前版本 v{current} 已是最新（仓库最新：{}{date_suffix}）",
                    release.tag_name
                ),
                Lang::En => format!(
                    "Version v{current} is up to date (latest release: {}{date_suffix})",
                    release.tag_name
                ),
            };
            inset.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .w_full()
                    .min_w_0()
                    .child(icon(IconName::CheckCircle, 16.0, theme.success))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .font(ui_font_medium())
                            .text_xs()
                            .line_height(px(17.0))
                            .text_color(theme.text_primary)
                            .child(detail),
                    ),
            )
        }
        UpdateState::NoReleasesYet { current } => {
            let msg = match lang {
                Lang::Zh => format!("仓库暂未发布正式版本（当前运行 v{current}）"),
                Lang::En => format!("No published releases yet on GitHub (running v{current})"),
            };
            inset.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .w_full()
                    .min_w_0()
                    .child(icon(IconName::Info, 15.0, theme.info))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .text_xs()
                            .line_height(px(17.0))
                            .text_color(theme.text_secondary)
                            .child(msg),
                    ),
            )
        }
        UpdateState::Available { current, release } => {
            let tag = release.tag_name.clone();
            let html_url = release.html_url.clone();
            let title_line = match lang {
                Lang::Zh => format!("发现新版本 {tag}"),
                Lang::En => format!("Update available: {tag}"),
            };

            let mut meta_parts = Vec::new();
            meta_parts.push(match lang {
                Lang::Zh => format!("当前 v{current}"),
                Lang::En => format!("Current v{current}"),
            });
            if let Some(date) = format_published_date(&release.published_at) {
                meta_parts.push(date.to_string());
            }
            if let Some(asset) = &release.windows_asset {
                if asset.size_bytes > 0 {
                    meta_parts.push(format_bytes_u64(asset.size_bytes));
                }
            }
            let meta_line = meta_parts.join(" · ");
            let notes_text = truncate_release_notes(&release.body, 1200);
            let has_asset = release.windows_asset.is_some();

            let mut actions = div()
                .flex()
                .items_center()
                .gap(px(8.0))
                .flex_wrap()
                .pt(px(2.0));

            if has_asset {
                actions = actions.child(
                    compact_button_with_icon(
                        "settings-download-update",
                        IconName::Download,
                        tr(lang, "下载并更新", "Download & Update"),
                        ButtonVariant::Primary,
                        false,
                        theme,
                    )
                    .on_click(cx.listener(|this, _, _window, cx| {
                        this.download_available_update(cx);
                    })),
                );
            }

            let url_for_btn = html_url.clone();
            actions = actions.child(
                compact_button_with_icon(
                    "settings-open-release-download",
                    IconName::ExternalLink,
                    tr(lang, "前往 GitHub 下载", "Download on GitHub"),
                    ButtonVariant::Secondary,
                    false,
                    theme,
                )
                .on_click(move |_, _window, cx| {
                    cx.open_url(&url_for_btn);
                }),
            );

            inset
                .border_color(theme.accent_border)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(8.0))
                        .w_full()
                        .min_w_0()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(7.0))
                                .min_w_0()
                                .child(icon(IconName::Download, 15.0, theme.accent))
                                .child(
                                    div()
                                        .font(ui_font_semibold())
                                        .text_size(px(13.0))
                                        .line_height(px(18.0))
                                        .text_color(theme.text_primary)
                                        .child(title_line),
                                )
                                .when(release.prerelease, |el| {
                                    el.child(pill_badge(
                                        tr(lang, "预发布", "Pre-release"),
                                        theme.warning_soft,
                                        theme.warning,
                                    ))
                                }),
                        )
                        .child(
                            div()
                                .font(mono_font())
                                .text_size(px(11.0))
                                .text_color(theme.text_muted)
                                .whitespace_nowrap()
                                .flex_shrink_0()
                                .child(format!("v{}", release.version)),
                        ),
                )
                .child(
                    div()
                        .text_xs()
                        .line_height(px(16.0))
                        .text_color(theme.text_muted)
                        .child(meta_line),
                )
                .when(!notes_text.is_empty(), |el| {
                    el.child(
                        div()
                            .id("settings-release-notes")
                            .w_full()
                            .max_h(px(110.0))
                            .overflow_y_scroll()
                            .p(px(9.0))
                            .rounded(px(8.0))
                            .bg(theme.card_bg)
                            .border_1()
                            .border_color(theme.border_subtle)
                            .text_xs()
                            .line_height(px(17.0))
                            .text_color(theme.text_secondary)
                            .child(notes_text),
                    )
                })
                .child(actions)
        }
        UpdateState::Downloading {
            release,
            downloaded_bytes,
            total_bytes,
        } => {
            let dl_str = format_bytes_u64(*downloaded_bytes);
            let (fraction, progress_meta) = match total_bytes {
                Some(total) if *total > 0 => {
                    let frac = (*downloaded_bytes as f32 / *total as f32).clamp(0.0, 1.0);
                    let pct = (frac * 100.0).round() as u32;
                    (frac, format!("{dl_str} / {} ({pct}%)", format_bytes_u64(*total)))
                }
                _ => (0.28, dl_str),
            };

            let heading = match lang {
                Lang::Zh => format!("正在下载 {}", release.tag_name),
                Lang::En => format!("Downloading {}", release.tag_name),
            };

            inset
                .border_color(theme.accent_border)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(8.0))
                        .w_full()
                        .min_w_0()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(7.0))
                                .min_w_0()
                                .child(icon(IconName::Download, 15.0, theme.accent))
                                .child(
                                    div()
                                        .font(ui_font_medium())
                                        .text_xs()
                                        .text_color(theme.text_primary)
                                        .child(heading),
                                ),
                        )
                        .child(
                            div()
                                .font(mono_font())
                                .text_size(px(11.0))
                                .text_color(theme.text_secondary)
                                .whitespace_nowrap()
                                .flex_shrink_0()
                                .child(progress_meta),
                        ),
                )
                .child(
                    div()
                        .w_full()
                        .h(px(6.0))
                        .rounded(px(RADIUS_PILL))
                        .bg(theme.track_bg)
                        .overflow_hidden()
                        .child(
                            div()
                                .h_full()
                                .w(relative(fraction.max(0.03)))
                                .rounded(px(RADIUS_PILL))
                                .bg(theme.accent),
                        ),
                )
        }
        UpdateState::ReadyToInstall {
            release,
            downloaded_path,
        } => {
            let file_name = downloaded_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("LovelyPNG-update.exe");
            let is_exe = downloaded_path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("exe"));

            let title_line = match lang {
                Lang::Zh => format!("已下载完成：{}", release.tag_name),
                Lang::En => format!("Ready to install: {}", release.tag_name),
            };
            let hint_line = if is_exe {
                match lang {
                    Lang::Zh => format!("安装包 {file_name} 已校验通过，重启后将自动完成替换。"),
                    Lang::En => format!(
                        "Verified {file_name}. Restarting will replace the current binary automatically."
                    ),
                }
            } else {
                match lang {
                    Lang::Zh => format!("压缩包 {file_name} 已下载，点击下方按钮在文件夹中查看。"),
                    Lang::En => format!(
                        "Archive {file_name} downloaded. Click below to reveal it in Explorer."
                    ),
                }
            };
            let btn_label = if is_exe {
                tr(lang, "立即重启并更新", "Restart & Update Now")
            } else {
                tr(lang, "打开安装包位置", "Reveal Update Package")
            };
            let html_url = release.html_url.clone();

            inset
                .border_color(theme.success.opacity(0.45))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(7.0))
                        .w_full()
                        .min_w_0()
                        .child(icon(IconName::CheckCircle, 16.0, theme.success))
                        .child(
                            div()
                                .font(ui_font_semibold())
                                .text_size(px(13.0))
                                .line_height(px(18.0))
                                .text_color(theme.text_primary)
                                .child(title_line),
                        ),
                )
                .child(
                    div()
                        .text_xs()
                        .line_height(px(17.0))
                        .text_color(theme.text_secondary)
                        .child(hint_line),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(8.0))
                        .flex_wrap()
                        .pt(px(2.0))
                        .child(
                            compact_button_with_icon(
                                "settings-apply-update",
                                IconName::RefreshCw,
                                btn_label,
                                ButtonVariant::Primary,
                                false,
                                theme,
                            )
                            .on_click(cx.listener(|this, _, _window, cx| {
                                this.apply_downloaded_update(cx);
                            })),
                        )
                        .child(
                            compact_button_with_icon(
                                "settings-ready-open-release",
                                IconName::ExternalLink,
                                tr(lang, "查看发布页", "View Release"),
                                ButtonVariant::Secondary,
                                false,
                                theme,
                            )
                            .on_click(move |_, _window, cx| {
                                cx.open_url(&html_url);
                            }),
                        ),
                )
        }
        UpdateState::Error(err_text) => {
            let err_msg = err_text.clone();
            inset
                .border_color(theme.danger.opacity(0.35))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(7.0))
                        .w_full()
                        .min_w_0()
                        .child(icon(IconName::AlertTriangle, 15.0, theme.danger))
                        .child(
                            div()
                                .font(ui_font_medium())
                                .text_xs()
                                .line_height(px(17.0))
                                .text_color(theme.danger)
                                .child(tr(lang, "更新操作失败", "Update failed")),
                        ),
                )
                .child(
                    div()
                        .text_xs()
                        .line_height(px(17.0))
                        .text_color(theme.text_secondary)
                        .child(err_msg),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(8.0))
                        .flex_wrap()
                        .pt(px(2.0))
                        .child(
                            compact_button_with_icon(
                                "settings-retry-update",
                                IconName::RefreshCw,
                                tr(lang, "重试", "Retry"),
                                ButtonVariant::Secondary,
                                false,
                                theme,
                            )
                            .on_click(cx.listener(|this, _, _window, cx| {
                                this.check_for_updates(false, cx);
                            })),
                        )
                        .child(
                            compact_button_with_icon(
                                "settings-error-open-releases",
                                IconName::ExternalLink,
                                tr(lang, "前往 GitHub 发布页", "Open GitHub Releases"),
                                ButtonVariant::Ghost,
                                false,
                                theme,
                            )
                            .on_click(|_, _window, cx| {
                                cx.open_url(GITHUB_RELEASES_URL);
                            }),
                        ),
                )
        }
    }
}

/// Renders the calm V2 Settings (`设置`) centered modal overlay.
pub fn render_settings_modal(
    app: &LovelyPngApp,
    window: &mut Window,
    cx: &mut Context<LovelyPngApp>,
) -> Stateful<Div> {
    let (
        theme,
        lang,
        theme_mode,
        default_safety_mode,
        auto_check_updates,
        check_prereleases,
        update_state,
    ) = {
        let store = app.store.read(cx);
        (
            store.prefs.theme_colors(),
            store.prefs.lang,
            store.prefs.theme_mode,
            store.prefs.default_safety_mode,
            store.prefs.auto_check_updates,
            store.prefs.check_prereleases,
            store.prefs.update_state.clone(),
        )
    };

    let viewport_h = f32::from(window.viewport_size().height);
    let max_modal_h = if viewport_h > 0.0 {
        (viewport_h - 48.0).clamp(420.0, 680.0)
    } else {
        680.0
    };

    let version_pill_text = format!("v{CURRENT_VERSION}");
    let repo_slug = format!("{GITHUB_OWNER}/{GITHUB_REPO}");
    let repo_display = format!("github.com/{repo_slug}");
    let about_meta = format!("MIT License · Rust + GPUI · {repo_slug}");
    let settings_path_tip: SharedString = settings_file_path().display().to_string().into();
    let tip_theme = theme;

    // --- Header ---
    let header = div()
        .flex()
        .items_center()
        .justify_between()
        .gap(px(10.0))
        .w_full()
        .px(px(20.0))
        .py(px(14.0))
        .border_b_1()
        .border_color(theme.border_subtle)
        .flex_shrink_0()
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(9.0))
                .child(icon(IconName::Settings, 17.0, theme.accent))
                .child(
                    div()
                        .font(ui_font_semibold())
                        .text_size(px(15.0))
                        .line_height(px(20.0))
                        .text_color(theme.text_primary)
                        .child(tr(lang, "设置", "Settings")),
                )
                .child(
                    div()
                        .px(px(6.5))
                        .py(px(2.0))
                        .rounded(px(5.0))
                        .bg(theme.slate_badge_bg)
                        .border_1()
                        .border_color(theme.border_subtle)
                        .font(mono_font())
                        .text_size(px(10.5))
                        .line_height(px(14.0))
                        .text_color(theme.text_muted)
                        .whitespace_nowrap()
                        .flex_shrink_0()
                        .child("Ctrl+,"),
                ),
        )
        .child(
            icon_only_button(
                "settings-modal-close",
                IconName::X,
                15.0,
                ButtonVariant::Ghost,
                false,
                &theme,
            )
            .on_click(cx.listener(|this, _, window, cx| {
                this.close_settings(window, cx);
            })),
        );

    // --- Section 1: Version & GitHub Updates ---
    let is_busy = update_state.is_busy();
    let check_btn_label = match &update_state {
        UpdateState::Checking => tr(lang, "检查中...", "Checking..."),
        UpdateState::Downloading { .. } => tr(lang, "下载中...", "Downloading..."),
        _ => tr(lang, "检查更新", "Check Updates"),
    };
    let mut check_btn = compact_button_with_icon(
        "settings-check-updates-btn",
        IconName::RefreshCw,
        check_btn_label,
        ButtonVariant::SoftAccent,
        false,
        &theme,
    );
    if is_busy {
        check_btn = check_btn.opacity(0.6).cursor_not_allowed();
    } else {
        check_btn = check_btn.on_click(cx.listener(|this, _, _window, cx| {
            this.check_for_updates(false, cx);
        }));
    }

    let brand_row = div()
        .flex()
        .items_center()
        .justify_between()
        .gap(px(12.0))
        .w_full()
        .min_w_0()
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(12.0))
                .flex_1()
                .min_w_0()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_center()
                        .size(px(44.0))
                        .rounded(px(10.0))
                        .bg(theme.subcard_bg)
                        .border_1()
                        .border_color(theme.border_subtle)
                        .overflow_hidden()
                        .flex_shrink_0()
                        .child(
                            img(app.logo_img.clone())
                                .size(px(44.0))
                                .rounded(px(10.0))
                                .object_fit(ObjectFit::Contain),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(3.0))
                        .flex_1()
                        .min_w_0()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(8.0))
                                .flex_wrap()
                                .child(
                                    div()
                                        .font(ui_font_semibold())
                                        .text_size(px(15.0))
                                        .line_height(px(20.0))
                                        .text_color(theme.text_primary)
                                        .whitespace_nowrap()
                                        .child("LovelyPNG"),
                                )
                                .child(
                                    div()
                                        .px(px(8.0))
                                        .py(px(1.5))
                                        .rounded(px(RADIUS_PILL))
                                        .bg(theme.accent_soft)
                                        .border_1()
                                        .border_color(theme.accent_border)
                                        .font(mono_font())
                                        .text_xs()
                                        .line_height(px(15.0))
                                        .text_color(theme.accent)
                                        .whitespace_nowrap()
                                        .flex_shrink_0()
                                        .child(version_pill_text),
                                ),
                        )
                        .child(
                            div()
                                .text_xs()
                                .line_height(px(16.0))
                                .text_color(theme.text_muted)
                                .child(repo_display),
                        ),
                ),
        )
        .child(check_btn);

    let update_inset = render_update_status_inset(&update_state, lang, &theme, cx);

    let links_row = div()
        .flex()
        .items_center()
        .gap(px(8.0))
        .flex_wrap()
        .child(
            compact_button_with_icon(
                "settings-open-github-repo",
                IconName::ExternalLink,
                tr(lang, "打开 GitHub 仓库", "Open GitHub Repo"),
                ButtonVariant::Secondary,
                false,
                &theme,
            )
            .on_click(|_, _window, cx| {
                cx.open_url(GITHUB_REPO_URL);
            }),
        )
        .child(
            compact_button_with_icon(
                "settings-open-github-releases",
                IconName::ExternalLink,
                tr(lang, "查看发布页", "View Releases"),
                ButtonVariant::Secondary,
                false,
                &theme,
            )
            .on_click(|_, _window, cx| {
                cx.open_url(GITHUB_RELEASES_URL);
            }),
        );

    let toggles_group = div()
        .flex()
        .flex_col()
        .gap(px(2.0))
        .w_full()
        .pt(px(2.0))
        .child(
            render_toggle_row(
                "settings-toggle-auto-update",
                tr(lang, "启动时自动检查更新", "Auto-check updates on startup"),
                tr(
                    lang,
                    "启动后在后台静默检查 GitHub 新版本",
                    "Silently check GitHub Releases shortly after launch",
                ),
                auto_check_updates,
                &theme,
            )
            .on_click(cx.listener(|this, _, _window, cx| {
                this.toggle_auto_check_updates(cx);
            })),
        )
        .child(
            render_toggle_row(
                "settings-toggle-prereleases",
                tr(lang, "包含预发布版本", "Include pre-release versions"),
                tr(
                    lang,
                    "接收 alpha / beta / rc 等测试渠道构建",
                    "Include alpha, beta, and release candidate builds",
                ),
                check_prereleases,
                &theme,
            )
            .on_click(cx.listener(|this, _, _window, cx| {
                this.toggle_check_prereleases(cx);
            })),
        );

    let section_updates = div()
        .flex()
        .flex_col()
        .gap(px(12.0))
        .w_full()
        .px(px(20.0))
        .py(px(16.0))
        .border_b_1()
        .border_color(theme.border_subtle)
        .child(render_section_heading(
            tr(lang, "版本与 GitHub 更新", "Version & GitHub Updates"),
            &theme,
        ))
        .child(brand_row)
        .child(update_inset)
        .child(links_row)
        .child(toggles_group);

    // --- Section 2: Appearance & Preferences ---
    let theme_switch = segmented_pill_container(&theme)
        .child(
            segmented_pill_item(
                "settings-theme-light",
                tr(lang, "浅色", "Light"),
                theme_mode == ThemeMode::Light,
                &theme,
            )
            .on_click(cx.listener(|this, _, window, cx| {
                this.set_theme_mode(ThemeMode::Light, window, cx);
            })),
        )
        .child(
            segmented_pill_item(
                "settings-theme-dark",
                tr(lang, "深色", "Dark"),
                theme_mode == ThemeMode::Dark,
                &theme,
            )
            .on_click(cx.listener(|this, _, window, cx| {
                this.set_theme_mode(ThemeMode::Dark, window, cx);
            })),
        );

    let lang_switch = segmented_pill_container(&theme)
        .child(
            segmented_pill_item(
                "settings-lang-zh",
                "简体中文",
                lang == Lang::Zh,
                &theme,
            )
            .on_click(cx.listener(|this, _, window, cx| {
                this.set_lang(Lang::Zh, window, cx);
            })),
        )
        .child(
            segmented_pill_item(
                "settings-lang-en",
                "English",
                lang == Lang::En,
                &theme,
            )
            .on_click(cx.listener(|this, _, window, cx| {
                this.set_lang(Lang::En, window, cx);
            })),
        );

    let is_free_mode = default_safety_mode == EditSafetyMode::FreeExperiment;
    let safety_switch = segmented_pill_container(&theme)
        .child(
            segmented_pill_item(
                "settings-safety-guided",
                tr(lang, "安全顺序", "Safe Guided"),
                !is_free_mode,
                &theme,
            )
            .on_click(cx.listener(|this, _, _window, cx| {
                this.set_default_safety_mode(EditSafetyMode::Guided, cx);
            })),
        )
        .child(
            segmented_pill_item(
                "settings-safety-free",
                tr(lang, "自由实验", "Free Experiment"),
                is_free_mode,
                &theme,
            )
            .on_click(cx.listener(|this, _, _window, cx| {
                this.set_default_safety_mode(EditSafetyMode::FreeExperiment, cx);
            })),
        );

    let section_prefs = div()
        .flex()
        .flex_col()
        .gap(px(8.0))
        .w_full()
        .px(px(20.0))
        .py(px(16.0))
        .border_b_1()
        .border_color(theme.border_subtle)
        .child(render_section_heading(
            tr(lang, "外观与偏好", "Appearance & Preferences"),
            &theme,
        ))
        .child(render_pref_row(
            tr(lang, "界面主题", "Theme"),
            tr(lang, "切换浅色瓷白或深色午夜工作台", "Switch between Daylight and Midnight themes"),
            theme_switch,
            &theme,
        ))
        .child(render_pref_row(
            tr(lang, "界面语言", "Language"),
            tr(lang, "立即切换中文与英文界面", "Switch UI language immediately"),
            lang_switch,
            &theme,
        ))
        .child(render_pref_row(
            tr(lang, "默认编辑模式", "Default Edit Mode"),
            tr(
                lang,
                "新建标签页默认采用规范安全顺序或自由实验",
                "Default safety guardrail applied to newly opened tabs",
            ),
            safety_switch,
            &theme,
        ));

    // --- Section 3: About ---
    let section_about = div()
        .flex()
        .flex_col()
        .gap(px(8.0))
        .w_full()
        .px(px(20.0))
        .py(px(14.0))
        .child(render_section_heading(tr(lang, "关于", "About"), &theme))
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(10.0))
                .w_full()
                .flex_wrap()
                .child(
                    div()
                        .text_xs()
                        .line_height(px(17.0))
                        .text_color(theme.text_secondary)
                        .child(about_meta),
                )
                .child(
                    div()
                        .id("settings-config-file-hint")
                        .px(px(7.0))
                        .py(px(2.0))
                        .rounded(px(6.0))
                        .bg(theme.subcard_bg)
                        .border_1()
                        .border_color(theme.border_subtle)
                        .font(mono_font())
                        .text_size(px(10.5))
                        .line_height(px(14.0))
                        .text_color(theme.text_muted)
                        .whitespace_nowrap()
                        .flex_shrink_0()
                        .tooltip(move |_window, cx| {
                            build_studio_tooltip(settings_path_tip.clone(), None, &tip_theme, cx)
                        })
                        .child("settings.json"),
                ),
        );

    // --- Scrollable Body ---
    let body = div()
        .id("settings-modal-body")
        .flex_1()
        .min_h_0()
        .w_full()
        .overflow_y_scroll()
        .track_scroll(&app.settings_scroll_handle)
        .flex()
        .flex_col()
        .child(section_updates)
        .child(section_prefs)
        .child(section_about);

    // --- Centered Modal Card ---
    let modal_card = div()
        .id("settings-modal-card")
        .w(px(560.0))
        .max_w_full()
        .max_h(px(max_modal_h))
        .rounded(px(RADIUS_CARD))
        .bg(theme.card_bg)
        .border_1()
        .border_color(theme.border_subtle)
        .shadow(theme.floating_shadow())
        .flex()
        .flex_col()
        .overflow_hidden()
        .occlude()
        .on_mouse_down(MouseButton::Left, |_, _, cx| {
            cx.stop_propagation();
        })
        .child(header)
        .child(body);

    // --- Translucent Backdrop ---
    div()
        .id("settings-modal-backdrop")
        .absolute()
        .inset_0()
        .flex()
        .items_center()
        .justify_center()
        .p(px(20.0))
        .bg(hexa_hsla(0x0F172A59))
        .on_mouse_down(
            MouseButton::Left,
            cx.listener(|this, _, window, cx| {
                this.close_settings(window, cx);
            }),
        )
        .child(modal_card)
}
