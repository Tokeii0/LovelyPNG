use std::collections::HashSet;

use gpui::prelude::*;
use gpui::{
    ClipboardItem, Context, Div, Entity, FontWeight, Hsla, MouseButton, Render, ScrollHandle,
    Stateful, Window, div, px, rgb,
};
use lovely_png_core::decoder::FilterStrategy;
use lovely_png_core::forensics;
use lovely_png_core::scanline::{
    ScanlineReport, ScanlineRowInfo, export_raw_unfiltered_scanlines, format_scanline_hex_lines,
    inspect_scanlines, patch_scanline_filter_bytes, reencode_idat_with_filter,
    zero_scanline_padding_bits,
};

use crate::components::{
    BentoTextInput, ButtonVariant, IconName, TextInputEvent, ToastLevel, bento_divider,
    compact_button, compact_button_with_icon, icon, icon_only_button, pill_badge,
    rounded_button_with_icon, segmented_pill_container, segmented_pill_item, status_dot,
};
use crate::i18n::{Lang, color_type_label, filter_short_name, format_bytes, format_bytes_delta, tr};
use crate::state::AppStore;
use crate::theme::{
    RADIUS_CARD, RADIUS_PILL, ThemeColors, hexa_hsla, mono_font, ui_font_medium, ui_font_semibold,
};

const ROWS_PER_PAGE: usize = 40;
const HEX_PREVIEW_COMPACT_BYTES: usize = 128;
const HEX_PREVIEW_EXPANDED_BYTES: usize = 512;

fn rgb_to_hsla(c: [u8; 3]) -> Hsla {
    let hex = ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | (c[2] as u32);
    rgb(hex).into()
}

fn filter_hsla(filter: u8, theme: &ThemeColors) -> Hsla {
    if filter <= 4 {
        rgb_to_hsla(forensics::filter_color_rgb(filter))
    } else {
        theme.danger
    }
}

fn format_bytes_hex_preview(bytes: &[u8], max_bytes: usize) -> String {
    if bytes.is_empty() {
        return String::new();
    }
    let mut out: String = bytes
        .iter()
        .take(max_bytes)
        .map(|b| format!("{b:02X}"))
        .collect::<Vec<_>>()
        .join(" ");
    if bytes.len() > max_bytes {
        out.push_str(" ...");
    }
    out
}

fn format_delta_summary(old_bytes: usize, new_bytes: usize) -> String {
    let pct = if old_bytes == 0 {
        0.0
    } else {
        ((new_bytes as f64 - old_bytes as f64) / (old_bytes as f64)) * 100.0
    };
    format!(
        "{} → {} ({pct:+.1}%)",
        format_bytes(old_bytes),
        format_bytes(new_bytes),
    )
}

fn parse_row_jump_input(raw: &str) -> Option<usize> {
    let trimmed = raw.trim().trim_start_matches('#');
    if trimmed.is_empty() {
        return None;
    }
    trimmed.parse::<usize>().ok()
}

/// Active filter pill in the left scanline data table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScanlineRowFilter {
    All,
    Anomalous,
    Filter(u8),
}

/// Cached `ScanlineReport` keyed by `(tab_id, render_revision)` so opening or scrolling stays 60fps.
struct ScanlineModalCache {
    tab_id: u64,
    render_revision: u64,
    result: Result<ScanlineReport, String>,
    anomalous_set: HashSet<usize>,
}

/// Exact before/after `IDAT` byte comparison banner shown after running Lossless Re-Filter.
#[derive(Debug, Clone)]
struct ReencodeDeltaBanner {
    tab_id: u64,
    strategy_zh: String,
    strategy_en: String,
    old_idat_bytes: usize,
    new_idat_bytes: usize,
}

/// Centered `880×660` Scanline Workbench modal (`扫描线深度处理工作台`) for row-level filter
/// forensics, lossless re-filtering, raw filter-byte patching, 1/2/4-bit padding-bit extraction
/// and zeroing, and dual-pane filtered vs unfiltered byte inspection.
pub struct ScanlineModalView {
    store: Entity<AppStore>,
    cache: Option<ScanlineModalCache>,
    row_filter: ScanlineRowFilter,
    page_index: usize,
    selected_row: usize,
    pending_patch_filter: u8,
    compression_level: u32,
    hex_show_more: bool,
    last_delta: Option<ReencodeDeltaBanner>,
    jump_row_input: Entity<BentoTextInput>,
    table_scroll_handle: ScrollHandle,
    right_scroll_handle: ScrollHandle,
}

impl ScanlineModalView {
    pub fn new(store: Entity<AppStore>, _window: &mut Window, cx: &mut Context<Self>) -> Self {
        cx.observe(&store, |_, _, cx| cx.notify()).detach();

        let jump_row_input = cx.new(|cx| {
            BentoTextInput::new(cx)
                .with_monospace(true)
                .with_placeholder("#0")
        });

        cx.subscribe(&jump_row_input, |this, _, ev: &TextInputEvent, cx| {
            if matches!(ev, TextInputEvent::Submitted(_)) {
                this.jump_to_entered_row(cx);
            }
        })
        .detach();

        Self {
            store,
            cache: None,
            row_filter: ScanlineRowFilter::All,
            page_index: 0,
            selected_row: 0,
            pending_patch_filter: 0,
            compression_level: 6,
            hex_show_more: false,
            last_delta: None,
            jump_row_input,
            table_scroll_handle: ScrollHandle::new(),
            right_scroll_handle: ScrollHandle::new(),
        }
    }

    fn close_modal(&self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            store.close_scanline_modal();
            cx.notify();
        });
    }

    fn sync_cache_with_active_tab(&mut self, theme: ThemeColors, cx: &mut Context<Self>) {
        self.jump_row_input
            .update(cx, |inp, _| inp.set_theme(theme));

        let snap = {
            let store = self.store.read(cx);
            let preferred_row = store.prefs.scanline_selected_row;
            store
                .active_tab()
                .map(|tab| (tab.id, tab.render_revision, tab.doc.clone(), preferred_row))
        };

        let Some((tab_id, rev, doc, preferred_row)) = snap else {
            self.cache = None;
            return;
        };

        let tab_changed = self.cache.as_ref().is_none_or(|c| c.tab_id != tab_id);
        let rev_changed = self
            .cache
            .as_ref()
            .is_none_or(|c| c.tab_id != tab_id || c.render_revision != rev);

        if tab_changed {
            self.row_filter = ScanlineRowFilter::All;
            self.page_index = 0;
            self.selected_row = preferred_row.unwrap_or(0);
            self.hex_show_more = false;
            if self.last_delta.as_ref().is_some_and(|d| d.tab_id != tab_id) {
                self.last_delta = None;
            }
        }

        if rev_changed {
            let result = inspect_scanlines(&doc).map_err(|e| e.to_string());
            let anomalous_set: HashSet<usize> = result
                .as_ref()
                .map(|rep| rep.anomalous_rows.iter().copied().collect())
                .unwrap_or_default();

            if let Ok(ref rep) = result {
                let max_row = rep.rows.len().saturating_sub(1);
                if let Some(pref) = preferred_row {
                    self.selected_row = pref.min(max_row);
                } else {
                    self.selected_row = self.selected_row.min(max_row);
                }
                if let Some(row) = rep.rows.get(self.selected_row) {
                    self.pending_patch_filter = row.filter_type.min(4);
                }
            }

            self.cache = Some(ScanlineModalCache {
                tab_id,
                render_revision: rev,
                result,
                anomalous_set,
            });
        }
    }

    fn select_row(&mut self, row_index: usize, filter_type: u8, cx: &mut Context<Self>) {
        self.selected_row = row_index;
        self.pending_patch_filter = filter_type.min(4);
        self.store.update(cx, |store, _| {
            store.prefs.scanline_selected_row = Some(row_index);
        });
        cx.notify();
    }

    fn jump_to_entered_row(&mut self, cx: &mut Context<Self>) {
        let raw = self.jump_row_input.read(cx).value().to_string();
        let Some(target) = parse_row_jump_input(&raw) else {
            return;
        };

        let Some(Ok(ref rep)) = self.cache.as_ref().map(|c| &c.result) else {
            return;
        };
        if rep.rows.is_empty() {
            return;
        }
        let clamped = target.min(rep.rows.len() - 1);
        let filter_byte = rep.rows[clamped].filter_type;

        // Reset filter to All if the target row would be hidden by the active filter pill.
        let anomalous_set = &self.cache.as_ref().unwrap().anomalous_set;
        let matches_current = match self.row_filter {
            ScanlineRowFilter::All => true,
            ScanlineRowFilter::Anomalous => anomalous_set.contains(&clamped),
            ScanlineRowFilter::Filter(f) => filter_byte == f,
        };
        if !matches_current {
            self.row_filter = ScanlineRowFilter::All;
        }

        // Compute the page containing `clamped` under the effective filter.
        let pos_in_filtered = match self.row_filter {
            ScanlineRowFilter::All => clamped,
            ScanlineRowFilter::Anomalous => rep
                .rows
                .iter()
                .filter(|r| anomalous_set.contains(&r.row_index))
                .position(|r| r.row_index == clamped)
                .unwrap_or(0),
            ScanlineRowFilter::Filter(f) => rep
                .rows
                .iter()
                .filter(|r| r.filter_type == f)
                .position(|r| r.row_index == clamped)
                .unwrap_or(0),
        };
        self.page_index = pos_in_filtered / ROWS_PER_PAGE;
        self.select_row(clamped, filter_byte, cx);
    }

    fn copy_text_with_toast(
        &self,
        text: String,
        zh: &'static str,
        en: &'static str,
        cx: &mut Context<Self>,
    ) {
        if text.is_empty() {
            return;
        }
        cx.write_to_clipboard(ClipboardItem::new_string(text));
        self.store.update(cx, |s, cx| {
            let lang = s.prefs.lang;
            s.prefs.show_toast(ToastLevel::Success, tr(lang, zh, en));
            cx.notify();
        });
    }

    fn export_raw_scanlines_action(&self, cx: &mut Context<Self>) {
        let input = {
            let store = self.store.read(cx);
            store.active_tab().map(|tab| {
                let stem = tab
                    .title
                    .trim_end_matches(".png")
                    .trim_end_matches(".PNG")
                    .to_string();
                let suggested = format!("{stem}_unfiltered.raw");
                (tab.doc.clone(), suggested, store.prefs.lang)
            })
        };
        let Some((doc, suggested, lang)) = input else {
            return;
        };

        let raw_bytes = match export_raw_unfiltered_scanlines(&doc) {
            Ok(bytes) => bytes,
            Err(err) => {
                self.store.update(cx, |s, cx| {
                    s.prefs.show_toast(
                        ToastLevel::Error,
                        match lang {
                            Lang::Zh => format!("导出原始扫描线失败：{err}"),
                            Lang::En => format!("Failed to export raw scanlines: {err}"),
                        },
                    );
                    cx.notify();
                });
                return;
            }
        };

        let store = self.store.clone();
        cx.spawn(async move |_this, cx| {
            let save_path = cx
                .background_executor()
                .spawn(async move {
                    rfd::FileDialog::new()
                        .set_title("Export Raw Unfiltered Scanlines")
                        .set_file_name(&suggested)
                        .save_file()
                })
                .await;

            let Some(path) = save_path else {
                return;
            };
            let byte_len = raw_bytes.len();
            let write_res = cx
                .background_executor()
                .spawn(async move { std::fs::write(&path, &raw_bytes) })
                .await;

            let _ = store.update(cx, |s, cx| {
                let lang = s.prefs.lang;
                match write_res {
                    Ok(()) => {
                        let msg = match lang {
                            Lang::Zh => {
                                format!("已导出原始去滤波扫描线（{}）", format_bytes(byte_len))
                            }
                            Lang::En => format!(
                                "Exported raw unfiltered scanlines ({})",
                                format_bytes(byte_len)
                            ),
                        };
                        s.prefs.show_toast(ToastLevel::Success, msg);
                    }
                    Err(e) => {
                        s.prefs.show_toast(ToastLevel::Error, format!("{e}"));
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn apply_lossless_refilter(
        &mut self,
        strategy: FilterStrategy,
        strategy_zh: &'static str,
        strategy_en: &'static str,
        cx: &mut Context<Self>,
    ) {
        let level = self.compression_level;
        let mut delta_out: Option<ReencodeDeltaBanner> = None;

        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let tab_id = tab.id;
            match reencode_idat_with_filter(&tab.doc, strategy, level) {
                Ok(res) => {
                    let label = match lang {
                        Lang::Zh => format!("无损重滤波：{strategy_zh} (L{level})"),
                        Lang::En => format!("Lossless Re-Filter: {strategy_en} (L{level})"),
                    };
                    tab.push_edit(label, res.doc);
                    let summary = format_delta_summary(res.old_idat_bytes, res.new_idat_bytes);
                    delta_out = Some(ReencodeDeltaBanner {
                        tab_id,
                        strategy_zh: format!("{strategy_zh} · 级别 {level}"),
                        strategy_en: format!("{strategy_en} · L{level}"),
                        old_idat_bytes: res.old_idat_bytes,
                        new_idat_bytes: res.new_idat_bytes,
                    });
                    store.prefs.show_toast(
                        ToastLevel::Success,
                        match lang {
                            Lang::Zh => format!("已完成无损重滤波（{strategy_zh}）：IDAT {summary}"),
                            Lang::En => format!("Re-filtered ({strategy_en}): IDAT {summary}"),
                        },
                    );
                }
                Err(err) => {
                    store.prefs.show_toast(
                        ToastLevel::Error,
                        match lang {
                            Lang::Zh => format!("无损重滤波失败：{err}"),
                            Lang::En => format!("Re-filter failed: {err}"),
                        },
                    );
                }
            }
            cx.notify();
        });

        if let Some(delta) = delta_out {
            self.last_delta = Some(delta);
            cx.notify();
        }
    }

    fn apply_single_row_raw_patch(&mut self, cx: &mut Context<Self>) {
        let row_idx = self.selected_row;
        let target_filter = self.pending_patch_filter.min(4);
        let level = self.compression_level;

        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            match patch_scanline_filter_bytes(&tab.doc, &[(row_idx, target_filter)], level) {
                Ok(patched_doc) => {
                    let fname = filter_short_name(target_filter);
                    let label = match lang {
                        Lang::Zh => {
                            format!("改写扫描行 #{row_idx} 原始滤波字节 → {target_filter} ({fname})")
                        }
                        Lang::En => {
                            format!("Patch row #{row_idx} raw filter byte -> {target_filter} ({fname})")
                        }
                    };
                    tab.push_edit(label, patched_doc);
                    store.prefs.show_toast(
                        ToastLevel::Warning,
                        match lang {
                            Lang::Zh => format!(
                                "已改写行 #{row_idx} 原始滤波字节为 {target_filter} ({fname})，可按 Ctrl+Z 撤销"
                            ),
                            Lang::En => format!(
                                "Patched row #{row_idx} raw filter byte to {target_filter} ({fname}); Ctrl+Z to undo"
                            ),
                        },
                    );
                }
                Err(err) => {
                    store.prefs.show_toast(
                        ToastLevel::Error,
                        match lang {
                            Lang::Zh => format!("改写单行滤波字节失败：{err}"),
                            Lang::En => format!("Row filter-byte patch failed: {err}"),
                        },
                    );
                }
            }
            cx.notify();
        });
    }

    fn zero_padding_bits_action(&mut self, cx: &mut Context<Self>) {
        let level = self.compression_level;
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            match zero_scanline_padding_bits(&tab.doc, level) {
                Ok((cleaned_doc, cleared_count)) => {
                    if cleared_count == 0 {
                        store.prefs.show_toast(
                            ToastLevel::Info,
                            tr(
                                lang,
                                "所有扫描行尾填充位已为 0，无需清零",
                                "All trailing padding bits are already zero",
                            ),
                        );
                    } else {
                        tab.push_edit(
                            tr(
                                lang,
                                "无损清零扫描行尾填充位",
                                "Zero scanline trailing padding bits",
                            ),
                            cleaned_doc,
                        );
                        store.prefs.show_toast(
                            ToastLevel::Success,
                            match lang {
                                Lang::Zh => format!("已无损清零 {cleared_count} 行尾部填充位"),
                                Lang::En => {
                                    format!("Losslessly zeroed padding bits on {cleared_count} row(s)")
                                }
                            },
                        );
                    }
                }
                Err(err) => {
                    store.prefs.show_toast(
                        ToastLevel::Error,
                        match lang {
                            Lang::Zh => format!("清零行尾填充位失败：{err}"),
                            Lang::En => format!("Failed to zero padding bits: {err}"),
                        },
                    );
                }
            }
            cx.notify();
        });
    }

    // -----------------------------------------------------------------------
    // Left Pane: Paginated Row Data Table (40 rows/page)
    // -----------------------------------------------------------------------

    fn render_left_table_pane(
        &self,
        report: &ScanlineReport,
        anomalous_set: &HashSet<usize>,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let total_rows = report.rows.len();
        let anomalous_count = report.anomalous_rows.len();
        let active_filter = self.row_filter;

        // Filter pills strip
        let mut filter_strip = div()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(px(4.0))
            .w_full()
            .px(px(12.0))
            .pt(px(10.0))
            .pb(px(8.0));

        let make_pill = |id: (&'static str, u64),
                         label: String,
                         active: bool,
                         dot_col: Option<Hsla>,
                         accent_override: Option<(Hsla, Hsla)>| {
            let (bg, fg, border) = if active {
                (theme.accent, theme.text_on_accent, theme.accent)
            } else if let Some((soft, col)) = accent_override {
                (soft, col, col.opacity(0.35))
            } else {
                (theme.subcard_bg, theme.text_secondary, theme.border_subtle)
            };
            let hover_bg = if active { bg } else { theme.surface_hover };

            div()
                .id(id)
                .flex()
                .items_center()
                .gap(px(4.0))
                .px(px(7.0))
                .py(px(3.0))
                .rounded(px(RADIUS_PILL))
                .bg(bg)
                .border_1()
                .border_color(border)
                .font(ui_font_medium())
                .text_size(px(10.5))
                .line_height(px(13.5))
                .text_color(fg)
                .whitespace_nowrap()
                .flex_shrink_0()
                .cursor_pointer()
                .hover(move |s| s.bg(hover_bg))
                .when_some(dot_col, |el, col| el.child(status_dot(col).size(px(6.0))))
                .child(label)
        };

        filter_strip = filter_strip
            .child(
                make_pill(
                    ("sl-filter-pill", 0),
                    match lang {
                        Lang::Zh => format!("全部行 ({total_rows})"),
                        Lang::En => format!("All ({total_rows})"),
                    },
                    active_filter == ScanlineRowFilter::All,
                    None,
                    None,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.row_filter = ScanlineRowFilter::All;
                    this.page_index = 0;
                    cx.notify();
                })),
            )
            .child(
                make_pill(
                    ("sl-filter-pill", 1),
                    match lang {
                        Lang::Zh => format!("异常行 ({anomalous_count})"),
                        Lang::En => format!("Anomalous ({anomalous_count})"),
                    },
                    active_filter == ScanlineRowFilter::Anomalous,
                    None,
                    (anomalous_count > 0).then_some((theme.warning_soft, theme.warning)),
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.row_filter = ScanlineRowFilter::Anomalous;
                    this.page_index = 0;
                    cx.notify();
                })),
            );

        for f in 0u8..5 {
            let cnt = report.filter_counts[f as usize];
            let f_col = filter_hsla(f, theme);
            let active = active_filter == ScanlineRowFilter::Filter(f);
            filter_strip = filter_strip.child(
                make_pill(
                    ("sl-filter-pill", 10 + f as u64),
                    format!("{} ({cnt})", filter_short_name(f)),
                    active,
                    Some(if active { theme.text_on_accent } else { f_col }),
                    None,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.row_filter = ScanlineRowFilter::Filter(f);
                    this.page_index = 0;
                    cx.notify();
                })),
            );
        }

        // Compute filtered row references & pagination slice
        let filtered_rows: Vec<&ScanlineRowInfo> = report
            .rows
            .iter()
            .filter(|r| match active_filter {
                ScanlineRowFilter::All => true,
                ScanlineRowFilter::Anomalous => anomalous_set.contains(&r.row_index),
                ScanlineRowFilter::Filter(f) => r.filter_type == f,
            })
            .collect();

        let filtered_len = filtered_rows.len();
        let total_pages = filtered_len.div_ceil(ROWS_PER_PAGE).max(1);
        let cur_page = self.page_index.min(total_pages - 1);
        let start = cur_page * ROWS_PER_PAGE;
        let end = (start + ROWS_PER_PAGE).min(filtered_len);
        let page_slice = if start < end {
            &filtered_rows[start..end]
        } else {
            &[]
        };

        // Pagination + Jump-to-row strip
        let can_prev = cur_page > 0;
        let can_next = cur_page + 1 < total_pages;

        let mut prev_btn = compact_button(
            "sl-page-prev",
            tr(lang, "上一页", "Prev"),
            ButtonVariant::Secondary,
            false,
            theme,
        )
        .h(px(24.0))
        .px(px(7.0));
        if can_prev {
            prev_btn = prev_btn.on_click(cx.listener(move |this, _, _, cx| {
                this.page_index = cur_page.saturating_sub(1);
                cx.notify();
            }));
        } else {
            prev_btn = prev_btn.opacity(0.45).cursor_not_allowed();
        }

        let mut next_btn = compact_button(
            "sl-page-next",
            tr(lang, "下一页", "Next"),
            ButtonVariant::Secondary,
            false,
            theme,
        )
        .h(px(24.0))
        .px(px(7.0));
        if can_next {
            next_btn = next_btn.on_click(cx.listener(move |this, _, _, cx| {
                this.page_index = cur_page + 1;
                cx.notify();
            }));
        } else {
            next_btn = next_btn.opacity(0.45).cursor_not_allowed();
        }

        let page_bar = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(6.0))
            .w_full()
            .px(px(12.0))
            .pb(px(8.0))
            .border_b_1()
            .border_color(theme.border_subtle)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(5.0))
                    .child(prev_btn)
                    .child(
                        div()
                            .font(mono_font())
                            .text_size(px(10.5))
                            .text_color(theme.text_secondary)
                            .whitespace_nowrap()
                            .child(format!("{}/{total_pages}", cur_page + 1)),
                    )
                    .child(next_btn),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(4.0))
                    .child(div().w(px(64.0)).child(self.jump_row_input.clone()))
                    .child(
                        compact_button(
                            "sl-jump-go",
                            tr(lang, "跳转", "Go"),
                            ButtonVariant::SoftAccent,
                            false,
                            theme,
                        )
                        .h(px(24.0))
                        .px(px(7.0))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.jump_to_entered_row(cx);
                        })),
                    ),
            );

        // Table Header Row
        let show_pass = report.interlaced;
        let table_header = div()
            .flex()
            .items_center()
            .gap(px(6.0))
            .w_full()
            .px(px(12.0))
            .py(px(6.0))
            .bg(theme.subcard_bg)
            .border_b_1()
            .border_color(theme.border_subtle)
            .font(ui_font_medium())
            .text_size(px(10.5))
            .text_color(theme.text_muted)
            .child(div().w(px(54.0)).flex_shrink_0().child(tr(lang, "行号", "Row")))
            .when(show_pass, |el| {
                el.child(div().w(px(34.0)).flex_shrink_0().child("Pass"))
            })
            .child(div().w(px(82.0)).flex_shrink_0().child(tr(lang, "滤波", "Filter")))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .text_right()
                    .child(tr(lang, "残差和", "Residual")),
            )
            .child(
                div()
                    .w(px(46.0))
                    .flex_shrink_0()
                    .text_right()
                    .child(tr(lang, "熵值", "Ent.")),
            )
            .child(
                div()
                    .w(px(48.0))
                    .flex_shrink_0()
                    .text_right()
                    .child(tr(lang, "填充位", "Pad")),
            );

        // Scrollable Row List
        let mut rows_col = div().flex().flex_col().w_full().min_w_0();
        if page_slice.is_empty() {
            rows_col = rows_col.child(
                div()
                    .flex()
                    .items_center()
                    .justify_center()
                    .w_full()
                    .py(px(32.0))
                    .text_xs()
                    .text_color(theme.text_muted)
                    .child(tr(lang, "当前筛选条件下无匹配扫描行", "No scanlines match this filter")),
            );
        } else {
            let hover_bg = theme.surface_hover;
            for row in page_slice {
                let row_idx = row.row_index;
                let f_byte = row.filter_type;
                let selected = self.selected_row == row_idx;
                let is_anom = anomalous_set.contains(&row_idx);
                let is_invalid_filter = f_byte >= 5;
                let f_col = filter_hsla(f_byte, theme);

                let filter_cell = if is_invalid_filter {
                    pill_badge(
                        format!("0x{f_byte:02X}"),
                        theme.danger_soft,
                        theme.danger,
                    )
                    .font(mono_font())
                    .text_size(px(10.0))
                    .px(px(5.0))
                    .py(px(1.0))
                } else {
                    div()
                        .flex()
                        .items_center()
                        .gap(px(5.0))
                        .child(status_dot(f_col).size(px(6.5)))
                        .child(
                            div()
                                .font(mono_font())
                                .text_size(px(10.5))
                                .text_color(theme.text_primary)
                                .whitespace_nowrap()
                                .child(format!("{f_byte} {}", filter_short_name(f_byte))),
                        )
                };

                let pad_cell = if row.trailing_padding_bits != 0 {
                    div().flex().justify_end().child(
                        pill_badge(
                            format!("0x{:X}", row.trailing_padding_bits),
                            theme.warning_soft,
                            theme.warning,
                        )
                        .font(mono_font())
                        .text_size(px(9.5))
                        .px(px(5.0))
                        .py(px(0.5)),
                    )
                } else if row.padding_bit_count > 0 {
                    div()
                        .font(mono_font())
                        .text_size(px(10.5))
                        .text_color(theme.text_muted)
                        .text_right()
                        .child("0")
                } else {
                    div()
                        .font(mono_font())
                        .text_size(px(10.5))
                        .text_color(theme.text_muted)
                        .text_right()
                        .child("—")
                };

                let row_bg = if selected {
                    theme.accent_soft
                } else if is_anom {
                    theme.warning.opacity(if theme.is_dark { 0.08 } else { 0.05 })
                } else {
                    theme.card_bg
                };

                rows_col = rows_col.child(
                    div()
                        .id(("sl-table-row", row_idx as u64))
                        .flex()
                        .items_center()
                        .gap(px(6.0))
                        .w_full()
                        .px(px(12.0))
                        .py(px(5.5))
                        .bg(row_bg)
                        .border_b_1()
                        .border_color(theme.border_subtle)
                        .when(selected, |el| el.border_l_2().border_color(theme.accent))
                        .cursor_pointer()
                        .hover(move |s| if selected { s } else { s.bg(hover_bg) })
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.select_row(row_idx, f_byte, cx);
                        }))
                        .child(
                            div()
                                .w(px(54.0))
                                .flex_shrink_0()
                                .flex()
                                .items_center()
                                .gap(px(4.0))
                                .child(
                                    div()
                                        .font(mono_font())
                                        .font_weight(if selected {
                                            FontWeight::SEMIBOLD
                                        } else {
                                            FontWeight::NORMAL
                                        })
                                        .text_size(px(11.0))
                                        .text_color(if selected {
                                            theme.accent
                                        } else {
                                            theme.text_primary
                                        })
                                        .whitespace_nowrap()
                                        .child(format!("#{row_idx}")),
                                )
                                .when(is_anom, |el| {
                                    el.child(
                                        status_dot(if is_invalid_filter {
                                            theme.danger
                                        } else {
                                            theme.warning
                                        })
                                        .size(px(5.5)),
                                    )
                                }),
                        )
                        .when(show_pass, |el| {
                            let pass_text = row
                                .pass
                                .map(|p| format!("P{p}"))
                                .unwrap_or_else(|| "—".to_string());
                            el.child(
                                div()
                                    .w(px(34.0))
                                    .flex_shrink_0()
                                    .font(mono_font())
                                    .text_size(px(10.5))
                                    .text_color(theme.indigo)
                                    .whitespace_nowrap()
                                    .child(pass_text),
                            )
                        })
                        .child(div().w(px(82.0)).flex_shrink_0().child(filter_cell))
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .font(mono_font())
                                .text_size(px(10.5))
                                .text_color(theme.text_secondary)
                                .text_right()
                                .child(format!("{}", row.residual_abs_sum)),
                        )
                        .child(
                            div()
                                .w(px(46.0))
                                .flex_shrink_0()
                                .font(mono_font())
                                .text_size(px(10.5))
                                .text_color(theme.text_secondary)
                                .text_right()
                                .child(format!("{:.2}", row.shannon_entropy)),
                        )
                        .child(div().w(px(48.0)).flex_shrink_0().child(pad_cell)),
                );
            }
        }

        div()
            .w(px(430.0))
            .flex_shrink_0()
            .h_full()
            .min_h_0()
            .flex()
            .flex_col()
            .border_r_1()
            .border_color(theme.border_subtle)
            .child(filter_strip)
            .child(page_bar)
            .child(table_header)
            .child(
                div()
                    .id("sl-table-scroll")
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .overflow_y_scroll()
                    .track_scroll(&self.table_scroll_handle)
                    .child(rows_col),
            )
    }

    // -----------------------------------------------------------------------
    // Right Pane: Re-Filter, Raw Filter-Byte Patch, Padding Bits & Dual Hex
    // -----------------------------------------------------------------------

    fn render_right_workbench_pane(
        &self,
        tab_id: u64,
        report: &ScanlineReport,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let selected_row_info = report.rows.get(self.selected_row).or_else(|| report.rows.first());

        // 0. Compact Zlib / IDAT Telemetry Strip
        let zlib_strip = div()
            .flex()
            .flex_col()
            .gap(px(3.0))
            .w_full()
            .min_w_0()
            .p(px(9.0))
            .rounded(px(9.0))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(theme.border_subtle)
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(6.0))
                    .w_full()
                    .child(
                        div()
                            .font(ui_font_medium())
                            .text_size(px(11.0))
                            .text_color(theme.text_secondary)
                            .child(tr(lang, "IDAT / Zlib 流概览", "IDAT / Zlib Stream")),
                    )
                    .child(
                        div()
                            .font(mono_font())
                            .text_size(px(10.5))
                            .text_color(theme.text_primary)
                            .whitespace_nowrap()
                            .child(format!(
                                "{} → {}",
                                format_bytes(report.compressed_idat_len),
                                format_bytes(report.raw_idat_len),
                            )),
                    ),
            )
            .child(
                div()
                    .font(mono_font())
                    .text_size(px(10.0))
                    .line_height(px(14.0))
                    .text_color(theme.text_muted)
                    .child(report.zlib_cmf_flg_desc.clone()),
            );

        // 1. Lossless Re-Filter Section
        let refilter_section = self.render_refilter_card(tab_id, lang, theme, cx);

        // 2. Single-Row Raw Filter-Byte Experimental Patcher
        let patch_section = selected_row_info
            .map(|row| self.render_single_row_patch_card(row, lang, theme, cx));

        // 3. 1/2/4-bit Trailing Padding-Bit Detection & Lossless Zeroing
        let padding_section = (report.bit_depth < 8)
            .then(|| self.render_padding_bits_card(report, lang, theme, cx));

        // 4. Dual-Pane Byte Comparison (Filtered vs Unfiltered)
        let dual_hex_section =
            selected_row_info.map(|row| self.render_dual_hex_card(row, lang, theme, cx));

        div()
            .id("sl-right-workbench-scroll")
            .flex_1()
            .min_w_0()
            .h_full()
            .min_h_0()
            .overflow_y_scroll()
            .track_scroll(&self.right_scroll_handle)
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(10.0))
                    .w_full()
                    .min_w_0()
                    .p(px(14.0))
                    .child(zlib_strip)
                    .child(refilter_section)
                    .when_some(patch_section, |el, s| el.child(s))
                    .when_some(padding_section, |el, s| el.child(s))
                    .when_some(dual_hex_section, |el, s| el.child(s)),
            )
    }

    fn render_refilter_card(
        &self,
        tab_id: u64,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let level = self.compression_level;

        let level_switcher = segmented_pill_container(theme)
            .child(
                segmented_pill_item("sl-comp-1", "L1", level == 1, theme)
                    .h(px(22.0))
                    .px(px(8.0))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.compression_level = 1;
                        cx.notify();
                    })),
            )
            .child(
                segmented_pill_item("sl-comp-6", "L6", level == 6, theme)
                    .h(px(22.0))
                    .px(px(8.0))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.compression_level = 6;
                        cx.notify();
                    })),
            )
            .child(
                segmented_pill_item("sl-comp-9", "L9", level == 9, theme)
                    .h(px(22.0))
                    .px(px(8.0))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.compression_level = 9;
                        cx.notify();
                    })),
            );

        let make_strat_btn = |id: &'static str,
                              label: &'static str,
                              variant: ButtonVariant,
                              strat: FilterStrategy,
                              zh: &'static str,
                              en: &'static str| {
            compact_button(id, label, variant, false, theme)
                .flex_1()
                .min_w_0()
                .h(px(28.0))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.apply_lossless_refilter(strat.clone(), zh, en, cx);
                }))
        };

        let row1 = div()
            .flex()
            .gap(px(5.0))
            .w_full()
            .child(make_strat_btn(
                "sl-refilter-0",
                "None (0)",
                ButtonVariant::Secondary,
                FilterStrategy::Fixed(0),
                "None (0)",
                "None (0)",
            ))
            .child(make_strat_btn(
                "sl-refilter-1",
                "Sub (1)",
                ButtonVariant::Secondary,
                FilterStrategy::Fixed(1),
                "Sub (1)",
                "Sub (1)",
            ))
            .child(make_strat_btn(
                "sl-refilter-2",
                "Up (2)",
                ButtonVariant::Secondary,
                FilterStrategy::Fixed(2),
                "Up (2)",
                "Up (2)",
            ));

        let row2 = div()
            .flex()
            .gap(px(5.0))
            .w_full()
            .child(make_strat_btn(
                "sl-refilter-3",
                "Avg (3)",
                ButtonVariant::Secondary,
                FilterStrategy::Fixed(3),
                "Avg (3)",
                "Avg (3)",
            ))
            .child(make_strat_btn(
                "sl-refilter-4",
                "Paeth (4)",
                ButtonVariant::Secondary,
                FilterStrategy::Fixed(4),
                "Paeth (4)",
                "Paeth (4)",
            ))
            .child(make_strat_btn(
                "sl-refilter-adaptive",
                tr(lang, "自适应最优", "Adaptive"),
                ButtonVariant::SoftAccent,
                FilterStrategy::AdaptiveMinSum,
                "自适应最优",
                "Adaptive",
            ));

        let delta_banner = self
            .last_delta
            .as_ref()
            .filter(|d| d.tab_id == tab_id)
            .map(|d| {
                let smaller = d.new_idat_bytes < d.old_idat_bytes;
                let equal = d.new_idat_bytes == d.old_idat_bytes;
                let (bg, fg, border) = if smaller {
                    (theme.success_soft, theme.success, theme.success.opacity(0.35))
                } else if equal {
                    (
                        theme.slate_badge_bg,
                        theme.slate_badge_fg,
                        theme.border_subtle,
                    )
                } else {
                    (theme.warning_soft, theme.warning, theme.warning.opacity(0.35))
                };
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(6.0))
                    .w_full()
                    .px(px(8.0))
                    .py(px(5.5))
                    .rounded(px(7.0))
                    .bg(bg)
                    .border_1()
                    .border_color(border)
                    .child(
                        div()
                            .font(ui_font_medium())
                            .text_size(px(10.5))
                            .text_color(fg)
                            .whitespace_nowrap()
                            .child(tr(lang, &d.strategy_zh, &d.strategy_en).to_string()),
                    )
                    .child(
                        div()
                            .font(mono_font())
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_size(px(10.5))
                            .text_color(fg)
                            .whitespace_nowrap()
                            .child(format!(
                                "{} → {} ({})",
                                format_bytes(d.old_idat_bytes),
                                format_bytes(d.new_idat_bytes),
                                format_bytes_delta(d.old_idat_bytes, d.new_idat_bytes),
                            )),
                    )
            });

        div()
            .flex()
            .flex_col()
            .gap(px(7.0))
            .w_full()
            .min_w_0()
            .p(px(10.0))
            .rounded(px(10.0))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(theme.border_subtle)
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(8.0))
                    .w_full()
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_size(px(12.0))
                            .text_color(theme.text_primary)
                            .child(tr(lang, "无损重滤波", "Lossless Re-Filter")),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.0))
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .text_color(theme.text_muted)
                                    .whitespace_nowrap()
                                    .child(tr(lang, "压缩级别", "Zlib")),
                            )
                            .child(level_switcher),
                    ),
            )
            .child(row1)
            .child(row2)
            .when_some(delta_banner, |el, b| el.child(b))
    }

    fn render_single_row_patch_card(
        &self,
        row: &ScanlineRowInfo,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let cur_f = row.filter_type;
        let pending = self.pending_patch_filter;
        let cur_badge = if cur_f <= 4 {
            format!("{cur_f} · {}", filter_short_name(cur_f))
        } else {
            format!("0x{cur_f:02X}")
        };

        let mut filter_btns = div().flex().gap(px(4.0)).w_full();
        for f in 0u8..5 {
            let active = pending == f;
            filter_btns = filter_btns.child(
                compact_button(
                    ("sl-patch-f", f as u64),
                    format!("{f} {}", filter_short_name(f)),
                    if active {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Secondary
                    },
                    active,
                    theme,
                )
                .flex_1()
                .min_w_0()
                .h(px(25.0))
                .px(px(2.0))
                .font(mono_font())
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.pending_patch_filter = f;
                    cx.notify();
                })),
            );
        }

        div()
            .flex()
            .flex_col()
            .gap(px(7.0))
            .w_full()
            .min_w_0()
            .p(px(10.0))
            .rounded(px(10.0))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(theme.border_subtle)
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(6.0))
                    .w_full()
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_size(px(12.0))
                            .text_color(theme.text_primary)
                            .child(match lang {
                                Lang::Zh => format!("单行滤波字节实验改写（行 #{}）", row.row_index),
                                Lang::En => format!("Raw Filter-Byte Patch (Row #{})", row.row_index),
                            }),
                    )
                    .child(
                        pill_badge(
                            cur_badge,
                            if cur_f <= 4 {
                                theme.slate_badge_bg
                            } else {
                                theme.danger_soft
                            },
                            if cur_f <= 4 {
                                theme.slate_badge_fg
                            } else {
                                theme.danger
                            },
                        )
                        .font(mono_font())
                        .text_size(px(10.0))
                        .px(px(6.0))
                        .py(px(1.0)),
                    ),
            )
            .child(
                div()
                    .text_size(px(10.5))
                    .line_height(px(14.5))
                    .text_color(theme.text_muted)
                    .child(tr(
                        lang,
                        "仅覆写该行开头 1 字节滤波标识而不重算残差，会改变解码像素（用于故障实验、修复或取证分析，支持撤销）",
                        "Overwrites only the leading filter byte without re-filtering residuals; alters decoded pixels (undoable)",
                    )),
            )
            .child(filter_btns)
            .child(
                rounded_button_with_icon(
                    "sl-patch-apply-btn",
                    IconName::Wrench,
                    tr(lang, "仅改写此行原始滤波字节", "Patch Selected Row Filter Byte"),
                    ButtonVariant::Danger,
                    false,
                    theme,
                )
                .w_full()
                .h(px(29.0))
                .text_xs()
                .on_click(cx.listener(|this, _, _, cx| {
                    this.apply_single_row_raw_patch(cx);
                })),
            )
    }

    fn render_padding_bits_card(
        &self,
        report: &ScanlineReport,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let nonzero = report.nonzero_padding_rows;
        let total = report.rows.len();
        let has_hidden = nonzero > 0;
        let hex_preview = format_bytes_hex_preview(&report.padding_bitstream_bytes, 64);
        let copy_payload = if !report.padding_ascii_preview.is_empty() {
            report.padding_ascii_preview.clone()
        } else {
            hex_preview.clone()
        };

        let mut card = div()
            .flex()
            .flex_col()
            .gap(px(7.0))
            .w_full()
            .min_w_0()
            .p(px(10.0))
            .rounded(px(10.0))
            .bg(if has_hidden {
                theme.warning_soft
            } else {
                theme.subcard_bg
            })
            .border_1()
            .border_color(if has_hidden {
                theme.warning.opacity(0.45)
            } else {
                theme.border_subtle
            })
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(6.0))
                    .w_full()
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_size(px(12.0))
                            .text_color(if has_hidden {
                                theme.warning
                            } else {
                                theme.text_primary
                            })
                            .child(match lang {
                                Lang::Zh => format!("{}-bit 行尾填充位检测", report.bit_depth),
                                Lang::En => format!("{}-bit Trailing Padding Bits", report.bit_depth),
                            }),
                    )
                    .child(
                        pill_badge(
                            match lang {
                                Lang::Zh => format!("非零行 {nonzero}/{total}"),
                                Lang::En => format!("Non-zero {nonzero}/{total}"),
                            },
                            if has_hidden {
                                theme.warning
                            } else {
                                theme.success_soft
                            },
                            if has_hidden {
                                theme.text_on_accent
                            } else {
                                theme.success
                            },
                        )
                        .font(mono_font())
                        .text_size(px(10.0))
                        .px(px(6.0))
                        .py(px(1.0)),
                    ),
            );

        if has_hidden {
            if !report.padding_ascii_preview.is_empty() {
                card = card.child(
                    div()
                        .w_full()
                        .min_w_0()
                        .p(px(7.0))
                        .rounded(px(7.0))
                        .bg(theme.card_bg)
                        .border_1()
                        .border_color(theme.border_subtle)
                        .font(mono_font())
                        .text_size(px(11.0))
                        .line_height(px(15.0))
                        .text_color(theme.text_primary)
                        .child(report.padding_ascii_preview.clone()),
                );
            }
            if !hex_preview.is_empty() {
                card = card.child(
                    div()
                        .w_full()
                        .min_w_0()
                        .font(mono_font())
                        .text_size(px(10.0))
                        .line_height(px(14.0))
                        .text_color(theme.text_secondary)
                        .child(hex_preview),
                );
            }
            card = card.child(
                div()
                    .flex()
                    .gap(px(6.0))
                    .w_full()
                    .child(
                        compact_button_with_icon(
                            "sl-pad-copy",
                            IconName::FileText,
                            tr(lang, "复制提取数据", "Copy Extracted"),
                            ButtonVariant::Secondary,
                            false,
                            theme,
                        )
                        .flex_1()
                        .h(px(28.0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.copy_text_with_toast(
                                copy_payload.clone(),
                                "已复制行尾填充位提取数据",
                                "Copied trailing padding-bit payload",
                                cx,
                            );
                        })),
                    )
                    .child(
                        compact_button_with_icon(
                            "sl-pad-zero",
                            IconName::Sparkles,
                            tr(lang, "无损清零行尾填充位", "Zero Padding Bits"),
                            ButtonVariant::Primary,
                            false,
                            theme,
                        )
                        .flex_1()
                        .h(px(28.0))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.zero_padding_bits_action(cx);
                        })),
                    ),
            );
        } else {
            card = card.child(
                div()
                    .text_xs()
                    .text_color(theme.text_secondary)
                    .child(tr(
                        lang,
                        "所有扫描行尾填充位均为 0（无隐藏残留数据）",
                        "All scanline trailing padding bits are zero",
                    )),
            );
        }

        card
    }

    fn render_dual_hex_card(
        &self,
        row: &ScanlineRowInfo,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let max_bytes = if self.hex_show_more {
            HEX_PREVIEW_EXPANDED_BYTES
        } else {
            HEX_PREVIEW_COMPACT_BYTES
        };
        let row_len = row.filtered_bytes.len();
        let can_expand = row_len > HEX_PREVIEW_COMPACT_BYTES;

        let filtered_lines = format_scanline_hex_lines(&row.filtered_bytes, max_bytes);
        let unfiltered_lines = format_scanline_hex_lines(&row.unfiltered_bytes, max_bytes);

        let copy_hex_payload = format!(
            "# Row {} (filter={} {}, {} px, {} B)\n[Filtered Residuals]\n{}\n\n[Unfiltered Samples]\n{}",
            row.row_index,
            row.filter_type,
            filter_short_name(row.filter_type),
            row.width_pixels,
            row_len,
            filtered_lines.join("\n"),
            unfiltered_lines.join("\n"),
        );

        let render_hex_block = |id: &'static str, title: &'static str, lines: Vec<String>| {
            let mut lines_col = div().flex().flex_col().gap(px(1.5));
            if lines.is_empty() {
                lines_col = lines_col.child(
                    div()
                        .font(mono_font())
                        .text_size(px(10.0))
                        .text_color(theme.text_muted)
                        .child("—"),
                );
            } else {
                for line in lines {
                    lines_col = lines_col.child(
                        div()
                            .font(mono_font())
                            .text_size(px(9.5))
                            .line_height(px(13.5))
                            .text_color(theme.text_primary)
                            .whitespace_nowrap()
                            .child(line),
                    );
                }
            }

            div()
                .flex()
                .flex_col()
                .gap(px(4.0))
                .w_full()
                .min_w_0()
                .child(
                    div()
                        .font(ui_font_medium())
                        .text_size(px(10.5))
                        .text_color(theme.text_secondary)
                        .child(title),
                )
                .child(
                    div()
                        .id(id)
                        .w_full()
                        .min_w_0()
                        .max_h(px(148.0))
                        .overflow_scroll()
                        .p(px(7.0))
                        .rounded(px(7.0))
                        .bg(theme.card_bg)
                        .border_1()
                        .border_color(theme.border_subtle)
                        .child(lines_col),
                )
        };

        let shown_len = row_len.min(max_bytes);
        let meta_text = match lang {
            Lang::Zh => format!("显示前 {shown_len} / {row_len} B"),
            Lang::En => format!("Showing {shown_len} / {row_len} B"),
        };

        div()
            .flex()
            .flex_col()
            .gap(px(7.0))
            .w_full()
            .min_w_0()
            .p(px(10.0))
            .rounded(px(10.0))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(theme.border_subtle)
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(6.0))
                    .w_full()
                    .child(
                        div()
                            .flex()
                            .items_baseline()
                            .gap(px(6.0))
                            .min_w_0()
                            .child(
                                div()
                                    .font(ui_font_semibold())
                                    .text_size(px(12.0))
                                    .text_color(theme.text_primary)
                                    .whitespace_nowrap()
                                    .child(tr(lang, "双栏字节对照", "Dual-Pane Row Hex")),
                            )
                            .child(
                                div()
                                    .font(mono_font())
                                    .text_size(px(10.0))
                                    .text_color(theme.text_muted)
                                    .whitespace_nowrap()
                                    .child(meta_text),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(4.0))
                            .flex_shrink_0()
                            .when(can_expand, |el| {
                                el.child(
                                    compact_button(
                                        "sl-hex-toggle-more",
                                        if self.hex_show_more {
                                            tr(lang, "收起 128 B", "128 B")
                                        } else {
                                            tr(lang, "展开 512 B", "512 B")
                                        },
                                        ButtonVariant::Ghost,
                                        false,
                                        theme,
                                    )
                                    .h(px(22.0))
                                    .px(px(6.0))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.hex_show_more = !this.hex_show_more;
                                        cx.notify();
                                    })),
                                )
                            })
                            .child(
                                compact_button_with_icon(
                                    "sl-hex-copy-row",
                                    IconName::Code,
                                    tr(lang, "复制行 Hex", "Copy Hex"),
                                    ButtonVariant::Secondary,
                                    false,
                                    theme,
                                )
                                .h(px(22.0))
                                .px(px(7.0))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.copy_text_with_toast(
                                        copy_hex_payload.clone(),
                                        "已复制当前扫描行双栏 Hex",
                                        "Copied scanline dual-pane Hex",
                                        cx,
                                    );
                                })),
                            ),
                    ),
            )
            .child(render_hex_block(
                "sl-hex-filtered-box",
                tr(lang, "滤波后残差字节 (Filtered Residuals)", "Filtered Residuals"),
                filtered_lines,
            ))
            .child(bento_divider(theme))
            .child(render_hex_block(
                "sl-hex-unfiltered-box",
                tr(lang, "去滤波原始像素字节 (Unfiltered Samples)", "Unfiltered Samples"),
                unfiltered_lines,
            ))
    }
}

impl Render for ScanlineModalView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let (is_open, theme, lang) = {
            let store = self.store.read(cx);
            (
                store.prefs.scanline_modal_open,
                store.prefs.theme_colors(),
                store.prefs.lang,
            )
        };

        if !is_open {
            return div().into_any_element();
        }

        self.sync_cache_with_active_tab(theme, cx);

        let viewport_h = f32::from(window.viewport_size().height);
        let modal_h = if viewport_h > 0.0 {
            (viewport_h * 0.86).clamp(420.0, 660.0)
        } else {
            660.0
        };

        // Telemetry pills for modal header
        let telemetry_badges = self.cache.as_ref().and_then(|c| {
            c.result.as_ref().ok().map(|rep| {
                let mut strip = div()
                    .flex()
                    .items_center()
                    .gap(px(5.0))
                    .flex_wrap()
                    .child(
                        pill_badge(
                            format!("{}×{}", rep.width, rep.height),
                            theme.slate_badge_bg,
                            theme.slate_badge_fg,
                        )
                        .font(mono_font())
                        .text_size(px(10.5))
                        .px(px(6.5))
                        .py(px(1.5)),
                    )
                    .child(
                        pill_badge(
                            format!(
                                "{} · {}-bit",
                                color_type_label(rep.color_type, lang),
                                rep.bit_depth,
                            ),
                            theme.indigo_soft,
                            theme.indigo,
                        )
                        .text_size(px(10.5))
                        .px(px(6.5))
                        .py(px(1.5)),
                    )
                    .child(
                        pill_badge(
                            format!("Stride {} B", rep.stride_bytes),
                            theme.slate_badge_bg,
                            theme.slate_badge_fg,
                        )
                        .font(mono_font())
                        .text_size(px(10.5))
                        .px(px(6.5))
                        .py(px(1.5)),
                    );

                if rep.interlaced {
                    strip = strip.child(
                        pill_badge("Adam7", theme.accent_soft, theme.accent)
                            .font(mono_font())
                            .text_size(px(10.5))
                            .px(px(6.5))
                            .py(px(1.5)),
                    );
                }

                if let Some([cmf, flg]) = rep.zlib_header {
                    strip = strip.child(
                        pill_badge(
                            format!("Zlib 0x{cmf:02X}{flg:02X}"),
                            theme.teal_soft,
                            theme.teal,
                        )
                        .font(mono_font())
                        .text_size(px(10.5))
                        .px(px(6.5))
                        .py(px(1.5)),
                    );
                }

                strip
            })
        });

        let has_report = self
            .cache
            .as_ref()
            .is_some_and(|c| c.result.is_ok());

        let mut export_btn = compact_button_with_icon(
            "sl-modal-export-raw",
            IconName::Download,
            tr(lang, "导出原始扫描线 (.raw)", "Export Raw (.raw)"),
            ButtonVariant::Secondary,
            false,
            &theme,
        )
        .h(px(28.0))
        .px(px(9.0));
        if has_report {
            export_btn = export_btn.on_click(cx.listener(|this, _, _, cx| {
                this.export_raw_scanlines_action(cx);
            }));
        } else {
            export_btn = export_btn.opacity(0.45).cursor_not_allowed();
        }

        // Header
        let header = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(10.0))
            .w_full()
            .px(px(18.0))
            .py(px(12.0))
            .border_b_1()
            .border_color(theme.border_subtle)
            .flex_shrink_0()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(10.0))
                    .flex_1()
                    .min_w_0()
                    .child(icon(IconName::Activity, 17.0, theme.accent))
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_size(px(14.5))
                            .line_height(px(20.0))
                            .text_color(theme.text_primary)
                            .whitespace_nowrap()
                            .child(tr(lang, "扫描线深度处理工作台", "Scanline Workbench")),
                    )
                    .when_some(telemetry_badges, |el, b| el.child(b)),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .flex_shrink_0()
                    .child(export_btn)
                    .child(
                        icon_only_button(
                            "sl-modal-close",
                            IconName::X,
                            15.0,
                            ButtonVariant::Ghost,
                            false,
                            &theme,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.close_modal(cx);
                        })),
                    ),
            );

        // Body
        let body = match self.cache.as_ref() {
            None => div()
                .flex_1()
                .min_h_0()
                .flex()
                .items_center()
                .justify_center()
                .text_xs()
                .text_color(theme.text_muted)
                .child(tr(lang, "请先打开一个 PNG 文档", "Open a PNG document first")),
            Some(cache) => match &cache.result {
                Ok(report) => div()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .flex()
                    .child(self.render_left_table_pane(
                        report,
                        &cache.anomalous_set,
                        lang,
                        &theme,
                        cx,
                    ))
                    .child(self.render_right_workbench_pane(
                        cache.tab_id,
                        report,
                        lang,
                        &theme,
                        cx,
                    )),
                Err(err_msg) => div()
                    .flex_1()
                    .min_h_0()
                    .flex()
                    .flex_col()
                    .items_center()
                    .justify_center()
                    .gap(px(8.0))
                    .p(px(24.0))
                    .child(icon(IconName::AlertTriangle, 24.0, theme.warning))
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_sm()
                            .text_color(theme.text_primary)
                            .child(tr(
                                lang,
                                "无法解析当前 PNG 的扫描线流",
                                "Unable to inspect PNG scanline stream",
                            )),
                    )
                    .child(
                        div()
                            .font(mono_font())
                            .text_xs()
                            .text_color(theme.text_secondary)
                            .child(err_msg.clone()),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme.text_muted)
                            .child(tr(
                                lang,
                                "若文件存在尺寸篡改、截断或 CgBI 压缩，请先在「智能修复」中还原",
                                "If dimensions are tampered, truncated, or CgBI-crushed, run Smart Repair first",
                            )),
                    ),
            },
        };

        // Centered 880×min(660, 86%) Modal Card
        let modal_card = div()
            .id("scanline-modal-card")
            .w(px(880.0))
            .max_w_full()
            .h(px(modal_h))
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

        // Full-Window Translucent Backdrop
        div()
            .id("scanline-modal-backdrop")
            .absolute()
            .inset_0()
            .flex()
            .items_center()
            .justify_center()
            .p(px(20.0))
            .bg(hexa_hsla(0x0F172A59))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.close_modal(cx);
                }),
            )
            .child(modal_card)
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_row_jump_input_handles_hash_prefix_and_whitespace() {
        assert_eq!(parse_row_jump_input("0"), Some(0));
        assert_eq!(parse_row_jump_input("#42"), Some(42));
        assert_eq!(parse_row_jump_input("  #128  "), Some(128));
        assert_eq!(parse_row_jump_input(""), None);
        assert_eq!(parse_row_jump_input("abc"), None);
    }

    #[test]
    fn format_bytes_hex_preview_and_delta_summary_format_cleanly() {
        assert_eq!(format_bytes_hex_preview(&[], 16), "");
        assert_eq!(format_bytes_hex_preview(&[0xDE, 0xAD, 0xBE], 2), "DE AD ...");
        let summary = format_delta_summary(1000, 900);
        assert!(summary.contains("1000 B"));
        assert!(summary.contains("900 B"));
        assert!(summary.contains("-10.0%"));
    }
}
