use std::cell::RefCell;
use std::ops::Range;

use gpui::prelude::*;
use gpui::{
    Bounds, BoxShadow, ClipboardItem, Context, ElementInputHandler, EntityInputHandler,
    EventEmitter, FocusHandle, KeyDownEvent, MouseButton, Pixels, Point, Render, SharedString,
    UTF16Selection, WeakFocusHandle, Window, canvas, div, point, px, size,
};

use crate::theme::{RADIUS_INPUT, ThemeColors, mono_font, ui_font, ui_font_medium};

thread_local! {
    static ACTIVE_TEXT_INPUT: RefCell<Option<WeakFocusHandle>> = const { RefCell::new(None) };
}

fn mark_active_text_input(handle: &FocusHandle) {
    ACTIVE_TEXT_INPUT.with(|slot| {
        *slot.borrow_mut() = Some(handle.downgrade());
    });
}

/// Returns `true` if any `BentoTextInput` currently holds keyboard focus in `window`.
///
/// Global keyboard shortcut handlers (such as `Space` to hold original) should bail out
/// when this returns `true` so normal typing and Windows Chinese IME remain undisturbed.
pub fn is_any_text_input_focused(window: &Window) -> bool {
    ACTIVE_TEXT_INPUT.with(|slot| {
        slot.borrow()
            .as_ref()
            .and_then(WeakFocusHandle::upgrade)
            .is_some_and(|h| h.is_focused(window))
    })
}

/// Events emitted by `Entity<BentoTextInput>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TextInputEvent {
    Changed(String),
    Submitted(String),
}

fn clamp_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn prev_char_boundary(s: &str, idx: usize) -> usize {
    let idx = clamp_char_boundary(s, idx);
    s[..idx]
        .char_indices()
        .next_back()
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn next_char_boundary(s: &str, idx: usize) -> usize {
    let idx = clamp_char_boundary(s, idx);
    if idx >= s.len() {
        return s.len();
    }
    s[idx..]
        .chars()
        .next()
        .map(|c| idx + c.len_utf8())
        .unwrap_or(s.len())
}

fn byte_offset_to_utf16(s: &str, byte_offset: usize) -> usize {
    let byte_offset = clamp_char_boundary(s, byte_offset);
    s[..byte_offset].encode_utf16().count()
}

fn utf16_offset_to_byte(s: &str, utf16_offset: usize) -> usize {
    let mut count = 0usize;
    for (byte_idx, ch) in s.char_indices() {
        if count >= utf16_offset {
            return byte_idx;
        }
        count += ch.len_utf16();
    }
    s.len()
}

fn sanitize_inserted_text(text: &str, multiline: bool) -> String {
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut out = String::with_capacity(normalized.len());
    for ch in normalized.chars() {
        if ch == '\n' {
            if multiline {
                out.push('\n');
            } else {
                out.push(' ');
            }
        } else if ch == '\t' {
            out.push(' ');
        } else if !ch.is_control() {
            out.push(ch);
        }
    }
    out
}

/// Rock-solid GPUI 0.2.2 Bento text input with full UTF-8 / Windows Chinese IME support,
/// cursor navigation, Select All / Copy / Cut / Paste, and single-line or multiline modes.
pub struct BentoTextInput {
    focus_handle: FocusHandle,
    value: String,
    cursor: usize,
    selected_all: bool,
    marked_range: Option<Range<usize>>,
    placeholder: SharedString,
    label: Option<SharedString>,
    multiline: bool,
    monospace: bool,
    theme: ThemeColors,
}

impl EventEmitter<TextInputEvent> for BentoTextInput {}

impl BentoTextInput {
    pub fn new(cx: &mut Context<Self>) -> Self {
        Self {
            focus_handle: cx.focus_handle(),
            value: String::new(),
            cursor: 0,
            selected_all: false,
            marked_range: None,
            placeholder: SharedString::default(),
            label: None,
            multiline: false,
            monospace: false,
            theme: ThemeColors::light(),
        }
    }

    pub fn with_value(mut self, value: impl Into<String>) -> Self {
        self.value = value.into();
        self.cursor = self.value.len();
        self.selected_all = false;
        self.marked_range = None;
        self
    }

    pub fn with_placeholder(mut self, placeholder: impl Into<SharedString>) -> Self {
        self.placeholder = placeholder.into();
        self
    }

    pub fn with_label(mut self, label: impl Into<SharedString>) -> Self {
        self.label = Some(label.into());
        self
    }

    pub fn with_multiline(mut self, multiline: bool) -> Self {
        self.multiline = multiline;
        self
    }

    pub fn with_monospace(mut self, monospace: bool) -> Self {
        self.monospace = monospace;
        self
    }

    pub fn with_theme(mut self, theme: ThemeColors) -> Self {
        self.theme = theme;
        self
    }

    pub fn value(&self) -> &str {
        &self.value
    }

    pub fn set_value(&mut self, value: impl Into<String>, cx: &mut Context<Self>) {
        let next = value.into();
        if self.value != next {
            self.value = next;
            self.cursor = self.value.len();
            self.selected_all = false;
            self.marked_range = None;
            cx.notify();
        }
    }

    pub fn set_placeholder(&mut self, placeholder: impl Into<SharedString>, cx: &mut Context<Self>) {
        self.placeholder = placeholder.into();
        cx.notify();
    }

    pub fn set_label(&mut self, label: Option<SharedString>, cx: &mut Context<Self>) {
        self.label = label;
        cx.notify();
    }

    pub fn set_theme(&mut self, theme: ThemeColors) {
        self.theme = theme;
    }

    pub fn clear(&mut self, cx: &mut Context<Self>) {
        self.value.clear();
        self.cursor = 0;
        self.selected_all = false;
        self.marked_range = None;
        cx.notify();
    }

    fn emit_change(&self, _window: &mut Window, cx: &mut Context<Self>) {
        cx.emit(TextInputEvent::Changed(self.value.clone()));
    }

    fn emit_submit(&self, _window: &mut Window, cx: &mut Context<Self>) {
        cx.emit(TextInputEvent::Submitted(self.value.clone()));
    }

    fn active_selection_bytes(&self) -> Range<usize> {
        if self.selected_all {
            0..self.value.len()
        } else {
            let c = clamp_char_boundary(&self.value, self.cursor);
            c..c
        }
    }

    fn insert_text_at_cursor(
        &mut self,
        raw_text: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let clean = sanitize_inserted_text(raw_text, self.multiline);
        if clean.is_empty() && !self.selected_all && self.marked_range.is_none() {
            return;
        }
        let replace_range = if let Some(marked) = self.marked_range.take() {
            clamp_char_boundary(&self.value, marked.start)
                ..clamp_char_boundary(&self.value, marked.end)
        } else {
            self.active_selection_bytes()
        };
        self.value.replace_range(replace_range.clone(), &clean);
        self.cursor = replace_range.start + clean.len();
        self.selected_all = false;
        self.emit_change(window, cx);
        cx.notify();
    }

    fn handle_key_down(
        &mut self,
        ev: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let key = ev.keystroke.key.as_str();
        let mods = ev.keystroke.modifiers;

        // Shortcut combinations (Ctrl on Windows, Cmd on macOS)
        if mods.secondary() && !mods.alt {
            match key {
                "a" => {
                    self.marked_range = None;
                    self.selected_all = !self.value.is_empty();
                    self.cursor = self.value.len();
                    cx.stop_propagation();
                    cx.notify();
                    return;
                }
                "c" => {
                    if !self.value.is_empty() {
                        cx.write_to_clipboard(ClipboardItem::new_string(self.value.clone()));
                    }
                    cx.stop_propagation();
                    return;
                }
                "x" => {
                    if !self.value.is_empty() {
                        cx.write_to_clipboard(ClipboardItem::new_string(self.value.clone()));
                        if self.selected_all {
                            self.value.clear();
                            self.cursor = 0;
                            self.selected_all = false;
                            self.marked_range = None;
                            self.emit_change(window, cx);
                            cx.notify();
                        }
                    }
                    cx.stop_propagation();
                    return;
                }
                "v" => {
                    if let Some(text) = cx.read_from_clipboard().and_then(|item| item.text()) {
                        self.insert_text_at_cursor(&text, window, cx);
                    }
                    cx.stop_propagation();
                    return;
                }
                "enter" if self.multiline => {
                    self.marked_range = None;
                    self.emit_submit(window, cx);
                    cx.stop_propagation();
                    return;
                }
                _ => {}
            }
        }

        // Navigation & editing keys (stop propagation so WM_CHAR does not emit control chars)
        match key {
            "backspace" => {
                self.marked_range = None;
                if self.selected_all {
                    self.value.clear();
                    self.cursor = 0;
                    self.selected_all = false;
                    self.emit_change(window, cx);
                } else if self.cursor > 0 {
                    let prev = prev_char_boundary(&self.value, self.cursor);
                    let cur = clamp_char_boundary(&self.value, self.cursor);
                    self.value.drain(prev..cur);
                    self.cursor = prev;
                    self.emit_change(window, cx);
                }
                cx.stop_propagation();
                cx.notify();
            }
            "delete" => {
                self.marked_range = None;
                if self.selected_all {
                    self.value.clear();
                    self.cursor = 0;
                    self.selected_all = false;
                    self.emit_change(window, cx);
                } else {
                    let cur = clamp_char_boundary(&self.value, self.cursor);
                    if cur < self.value.len() {
                        let next = next_char_boundary(&self.value, cur);
                        self.value.drain(cur..next);
                        self.emit_change(window, cx);
                    }
                }
                cx.stop_propagation();
                cx.notify();
            }
            "left" => {
                self.marked_range = None;
                if self.selected_all {
                    self.selected_all = false;
                    self.cursor = 0;
                } else {
                    self.cursor = prev_char_boundary(&self.value, self.cursor);
                }
                cx.stop_propagation();
                cx.notify();
            }
            "right" => {
                self.marked_range = None;
                if self.selected_all {
                    self.selected_all = false;
                    self.cursor = self.value.len();
                } else {
                    self.cursor = next_char_boundary(&self.value, self.cursor);
                }
                cx.stop_propagation();
                cx.notify();
            }
            "home" => {
                self.marked_range = None;
                self.selected_all = false;
                self.cursor = 0;
                cx.stop_propagation();
                cx.notify();
            }
            "end" => {
                self.marked_range = None;
                self.selected_all = false;
                self.cursor = self.value.len();
                cx.stop_propagation();
                cx.notify();
            }
            "enter" => {
                self.marked_range = None;
                if self.multiline {
                    self.insert_text_at_cursor("\n", window, cx);
                } else {
                    self.emit_submit(window, cx);
                }
                cx.stop_propagation();
            }
            "escape" => {
                if self.selected_all || self.marked_range.is_some() {
                    self.selected_all = false;
                    self.marked_range = None;
                    cx.stop_propagation();
                    cx.notify();
                }
            }
            _ => {
                // Leave normal printable typing unstopped so Windows TranslateMessage dispatches
                // WM_CHAR and WM_IME_COMPOSITION into EntityInputHandler::replace_text_in_range.
                // This enables full ASCII + Chinese Pinyin IME input without double characters!
            }
        }
    }
}

impl EntityInputHandler for BentoTextInput {
    fn text_for_range(
        &mut self,
        range_utf16: Range<usize>,
        adjusted_range: &mut Option<Range<usize>>,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<String> {
        let start = utf16_offset_to_byte(&self.value, range_utf16.start);
        let end = utf16_offset_to_byte(&self.value, range_utf16.end).max(start);
        *adjusted_range = Some(
            byte_offset_to_utf16(&self.value, start)..byte_offset_to_utf16(&self.value, end),
        );
        Some(self.value[start..end].to_string())
    }

    fn selected_text_range(
        &mut self,
        _ignore_disabled_input: bool,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<UTF16Selection> {
        let sel = self.active_selection_bytes();
        let range = byte_offset_to_utf16(&self.value, sel.start)
            ..byte_offset_to_utf16(&self.value, sel.end);
        Some(UTF16Selection {
            range,
            reversed: false,
        })
    }

    fn marked_text_range(
        &self,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<Range<usize>> {
        self.marked_range.as_ref().map(|r| {
            byte_offset_to_utf16(&self.value, r.start)..byte_offset_to_utf16(&self.value, r.end)
        })
    }

    fn unmark_text(&mut self, _window: &mut Window, cx: &mut Context<Self>) {
        if self.marked_range.take().is_some() {
            cx.notify();
        }
    }

    fn replace_text_in_range(
        &mut self,
        range_utf16: Option<Range<usize>>,
        text: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let clean = sanitize_inserted_text(text, self.multiline);
        let byte_range = if let Some(r) = range_utf16 {
            let s = utf16_offset_to_byte(&self.value, r.start);
            let e = utf16_offset_to_byte(&self.value, r.end).max(s);
            s..e
        } else if let Some(marked) = self.marked_range.take() {
            clamp_char_boundary(&self.value, marked.start)
                ..clamp_char_boundary(&self.value, marked.end)
        } else {
            self.active_selection_bytes()
        };

        if clean.is_empty() && byte_range.is_empty() {
            return;
        }

        self.value.replace_range(byte_range.clone(), &clean);
        self.cursor = byte_range.start + clean.len();
        self.selected_all = false;
        self.marked_range = None;
        self.emit_change(window, cx);
        cx.notify();
    }

    fn replace_and_mark_text_in_range(
        &mut self,
        range_utf16: Option<Range<usize>>,
        new_text: &str,
        new_selected_range_utf16: Option<Range<usize>>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let clean = sanitize_inserted_text(new_text, self.multiline);
        let byte_range = if let Some(r) = range_utf16 {
            let s = utf16_offset_to_byte(&self.value, r.start);
            let e = utf16_offset_to_byte(&self.value, r.end).max(s);
            s..e
        } else if let Some(marked) = self.marked_range.take() {
            clamp_char_boundary(&self.value, marked.start)
                ..clamp_char_boundary(&self.value, marked.end)
        } else {
            self.active_selection_bytes()
        };

        self.value.replace_range(byte_range.clone(), &clean);
        let mark_end = byte_range.start + clean.len();
        self.marked_range = if clean.is_empty() {
            None
        } else {
            Some(byte_range.start..mark_end)
        };
        self.cursor = if let Some(sel) = new_selected_range_utf16 {
            byte_range.start + utf16_offset_to_byte(&clean, sel.end)
        } else {
            mark_end
        };
        self.selected_all = false;
        self.emit_change(window, cx);
        cx.notify();
    }

    fn bounds_for_range(
        &mut self,
        _range_utf16: Range<usize>,
        element_bounds: Bounds<Pixels>,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<Bounds<Pixels>> {
        // Position the Windows IME candidate popup cleanly right beneath the input field.
        Some(Bounds::new(
            point(
                element_bounds.origin.x + px(10.0),
                element_bounds.origin.y + px(4.0),
            ),
            size(px(2.0), (element_bounds.size.height - px(8.0)).max(px(18.0))),
        ))
    }

    fn character_index_for_point(
        &mut self,
        _point: Point<Pixels>,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<usize> {
        Some(byte_offset_to_utf16(&self.value, self.cursor))
    }
}

impl Render for BentoTextInput {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = self.theme;
        let is_focused = self.focus_handle.is_focused(window);
        if is_focused {
            mark_active_text_input(&self.focus_handle);
        }
        let font = if self.monospace {
            mono_font()
        } else {
            ui_font()
        };
        let cursor = clamp_char_boundary(&self.value, self.cursor);
        let focus_handle_for_paint = self.focus_handle.clone();
        let entity_for_paint = cx.entity();

        let caret = || {
            div()
                .w(px(2.0))
                .h(px(16.0))
                .rounded(px(1.0))
                .bg(theme.accent)
                .flex_shrink_0()
        };

        let content_el = if self.value.is_empty() {
            div()
                .flex()
                .items_center()
                .w_full()
                .when(is_focused, |el| el.child(caret()))
                .child(
                    div()
                        .text_color(theme.text_muted)
                        .truncate()
                        .child(self.placeholder.clone()),
                )
        } else if self.selected_all && is_focused {
            div()
                .flex()
                .items_center()
                .w_full()
                .child(
                    div()
                        .px(px(2.0))
                        .rounded(px(4.0))
                        .bg(theme.accent_soft)
                        .text_color(theme.text_primary)
                        .child(self.value.clone()),
                )
        } else if self.multiline {
            let mut lines_col = div().flex().flex_col().gap(px(2.0)).w_full();
            let mut offset = 0usize;
            let raw_lines: Vec<&str> = self.value.split('\n').collect();
            for (ix, line) in raw_lines.iter().enumerate() {
                let line_start = offset;
                let line_end = line_start + line.len();
                let cursor_in_line = is_focused && cursor >= line_start && cursor <= line_end;
                if cursor_in_line {
                    let local = clamp_char_boundary(line, cursor - line_start);
                    let before = line[..local].to_string();
                    let after = line[local..].to_string();
                    lines_col = lines_col.child(
                        div()
                            .flex()
                            .items_center()
                            .min_h(px(18.0))
                            .w_full()
                            .when(!before.is_empty(), |el| el.child(before))
                            .child(caret())
                            .when(!after.is_empty(), |el| el.child(after)),
                    );
                } else {
                    lines_col = lines_col.child(
                        div()
                            .min_h(px(18.0))
                            .w_full()
                            .child(if line.is_empty() {
                                " ".to_string()
                            } else {
                                (*line).to_string()
                            }),
                    );
                }
                offset = line_end + if ix + 1 < raw_lines.len() { 1 } else { 0 };
            }
            lines_col
        } else if is_focused {
            let before = self.value[..cursor].to_string();
            let after = self.value[cursor..].to_string();
            div()
                .flex()
                .items_center()
                .w_full()
                .overflow_hidden()
                .whitespace_nowrap()
                .when(!before.is_empty(), |el| el.child(before))
                .child(caret())
                .when(!after.is_empty(), |el| el.child(after))
        } else {
            div()
                .w_full()
                .truncate()
                .child(self.value.clone())
        };

        let border_col = if is_focused {
            theme.accent
        } else {
            theme.border
        };
        let hover_border = if is_focused {
            theme.accent
        } else {
            theme.border_strong
        };

        let mut field = div()
            .relative()
            .w_full()
            .px(px(11.0))
            .py(px(if self.multiline { 9.0 } else { 7.0 }))
            .min_h(px(if self.multiline { 76.0 } else { 34.0 }))
            .rounded(px(RADIUS_INPUT))
            .bg(theme.input_bg)
            .border_1()
            .border_color(border_col)
            .font(font)
            .text_sm()
            .text_color(theme.text_primary)
            .cursor_text()
            .track_focus(&self.focus_handle)
            .hover(move |s| s.border_color(hover_border))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _ev, window, cx| {
                    mark_active_text_input(&this.focus_handle);
                    window.focus(&this.focus_handle);
                    this.selected_all = false;
                    this.cursor = this.value.len();
                    cx.notify();
                }),
            )
            .on_key_down(cx.listener(Self::handle_key_down))
            .child(content_el)
            .child(
                // Registers the native Windows/macOS IME EntityInputHandler during paint
                canvas(
                    |_bounds, _window, _cx| (),
                    move |b, _, window, cx| {
                        window.handle_input(
                            &focus_handle_for_paint,
                            ElementInputHandler::new(b, entity_for_paint),
                            cx,
                        );
                    },
                )
                .absolute()
                .inset_0(),
            );

        if is_focused {
            field = field.shadow(vec![BoxShadow {
                color: theme.focus_ring,
                offset: point(px(0.0), px(0.0)),
                blur_radius: px(0.0),
                spread_radius: px(2.5),
            }]);
        }

        div()
            .flex()
            .flex_col()
            .gap(px(5.0))
            .w_full()
            .when_some(self.label.clone(), |el, lbl| {
                el.child(
                    div()
                        .font(ui_font_medium())
                        .text_xs()
                        .text_color(theme.text_secondary)
                        .child(lbl),
                )
            })
            .child(field)
    }
}
