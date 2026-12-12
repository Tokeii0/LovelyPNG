#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod assets;
mod components;
mod i18n;
mod onnx_ai;
mod state;
mod theme;
mod updater;
mod views;

use std::path::PathBuf;

use gpui::prelude::*;
use gpui::{App, Application, Bounds, TitlebarOptions, WindowBounds, WindowOptions, px, size};
use lovely_png_core::ChannelView;

use crate::app::{LovelyPngApp, StartupOptions, localized_window_title};
use crate::i18n::Lang;
use crate::state::{CanvasOverlayMode, CompareMode, ExpertInspectorTab, WorkspaceMode};
use crate::theme::ThemeMode;

fn parse_startup_options<I>(args: I) -> StartupOptions
where
    I: IntoIterator<Item = String>,
{
    let mut opts = StartupOptions::default();
    let mut iter = args.into_iter();
    let mut positional_only = false;

    while let Some(arg) = iter.next() {
        if positional_only {
            opts.files.push(PathBuf::from(arg));
            continue;
        }
        if arg == "--" {
            positional_only = true;
            continue;
        }

        let (flag, inline_val) = match arg.split_once('=') {
            Some((k, v)) if k.starts_with("--") => (k.to_string(), Some(v.to_string())),
            _ => (arg, None),
        };

        let next_val = |inline: Option<String>, it: &mut I::IntoIter| -> Option<String> {
            inline.or_else(|| it.next())
        };

        match flag.as_str() {
            "--sample" => {
                if let Some(val) = next_val(inline_val, &mut iter) {
                    if !val.trim().is_empty() {
                        opts.samples.push(val);
                    }
                }
            }
            "--mode" => {
                if let Some(val) = next_val(inline_val, &mut iter) {
                    match val.to_ascii_lowercase().as_str() {
                        "easy" | "studio" => opts.mode = Some(WorkspaceMode::Easy),
                        "expert" | "lab" => opts.mode = Some(WorkspaceMode::Expert),
                        _ => {}
                    }
                }
            }
            "--theme" => {
                if let Some(val) = next_val(inline_val, &mut iter) {
                    match val.to_ascii_lowercase().as_str() {
                        "light" => opts.theme = Some(ThemeMode::Light),
                        "dark" => opts.theme = Some(ThemeMode::Dark),
                        _ => {}
                    }
                }
            }
            "--lang" => {
                if let Some(val) = next_val(inline_val, &mut iter) {
                    match val.to_ascii_lowercase().as_str() {
                        "zh" | "zh-cn" | "cn" => opts.lang = Some(Lang::Zh),
                        "en" | "en-us" => opts.lang = Some(Lang::En),
                        _ => {}
                    }
                }
            }
            "--inspector" => {
                if let Some(val) = next_val(inline_val, &mut iter) {
                    match val.to_ascii_lowercase().as_str() {
                        "struct" | "structured" => {
                            opts.inspector_tab = Some(ExpertInspectorTab::Structured)
                        }
                        "hex" => opts.inspector_tab = Some(ExpertInspectorTab::Hex),
                        "forensics" | "stego" => {
                            opts.inspector_tab = Some(ExpertInspectorTab::Forensics)
                        }
                        "diag" | "diagnostics" | "valid" => {
                            opts.inspector_tab = Some(ExpertInspectorTab::Diagnostics)
                        }
                        "repair" | "fix" => {
                            opts.inspector_tab = Some(ExpertInspectorTab::Repair)
                        }
                        _ => {}
                    }
                }
            }
            "--compare" => {
                if let Some(val) = next_val(inline_val, &mut iter) {
                    match val.to_ascii_lowercase().as_str() {
                        "split" => opts.compare_mode = Some(CompareMode::Split),
                        "side" | "side_by_side" | "sidebyside" => {
                            opts.compare_mode = Some(CompareMode::SideBySide)
                        }
                        "diff" | "heatmap" => opts.compare_mode = Some(CompareMode::DiffHeatmap),
                        "result" | "single" | "modified" => {
                            opts.compare_mode = Some(CompareMode::SingleModified)
                        }
                        "orig" | "original" | "hold" => {
                            opts.compare_mode = Some(CompareMode::HoldOriginal)
                        }
                        _ => {}
                    }
                }
            }
            "--overlay" => {
                if let Some(val) = next_val(inline_val, &mut iter) {
                    match val.to_ascii_lowercase().as_str() {
                        "normal" | "rgba" => opts.overlay_mode = Some(CanvasOverlayMode::Normal),
                        "filters" | "filter" | "heatmap" => {
                            opts.overlay_mode = Some(CanvasOverlayMode::FilterHeatmap)
                        }
                        "bit0" | "r0" => {
                            opts.overlay_mode = Some(CanvasOverlayMode::BitPlane {
                                channel: 0,
                                bit: 0,
                            })
                        }
                        "lsb" => opts.overlay_mode = Some(CanvasOverlayMode::LsbHighlight),
                        "r" | "red" => {
                            opts.overlay_mode = Some(CanvasOverlayMode::Channel(ChannelView::Red))
                        }
                        "g" | "green" => {
                            opts.overlay_mode = Some(CanvasOverlayMode::Channel(ChannelView::Green))
                        }
                        "b" | "blue" => {
                            opts.overlay_mode = Some(CanvasOverlayMode::Channel(ChannelView::Blue))
                        }
                        "a" | "alpha" => {
                            opts.overlay_mode = Some(CanvasOverlayMode::Channel(ChannelView::Alpha))
                        }
                        _ => {}
                    }
                }
            }
            "--auto-repair" => {
                opts.auto_repair = inline_val
                    .as_deref()
                    .is_none_or(|v| !matches!(v.to_ascii_lowercase().as_str(), "0" | "false" | "no"));
            }
            other if !other.starts_with('-') => {
                opts.files.push(PathBuf::from(other));
            }
            _ => {}
        }
    }

    opts
}

fn choose_initial_window_size(cx: &App) -> (f32, f32) {
    if let Some(display) = cx.primary_display() {
        let bounds = display.bounds();
        let dw = f32::from(bounds.size.width);
        let dh = f32::from(bounds.size.height);
        if dw >= 1460.0 && dh >= 840.0 {
            (1440.0, 810.0)
        } else if dw >= 1300.0 && dh >= 750.0 {
            (1280.0, 720.0)
        } else {
            (1120.0, 630.0)
        }
    } else {
        (1440.0, 810.0)
    }
}

fn main() {
    if onnx_ai::run_worker_if_requested() {
        return;
    }
    let startup_options = parse_startup_options(std::env::args().skip(1));

    Application::new()
        .with_assets(assets::LovelyAssets)
        .run(move |cx: &mut App| {
        let (win_w, win_h) = choose_initial_window_size(cx);
        let bounds = Bounds::centered(None, size(px(win_w), px(win_h)), cx);

        let initial_title = localized_window_title(startup_options.lang.unwrap_or(Lang::Zh));
        // On Windows (gpui 0.2.2), `appears_transparent: true` sets `hide_title_bar = true`,
        // stripping the native Win32 caption via `WM_NCCALCSIZE` while preserving resize borders,
        // Aero Snap, DWM shadow/rounded corners, and setting the taskbar/Alt-Tab window title.
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            titlebar: Some(TitlebarOptions {
                title: Some(initial_title.into()),
                appears_transparent: true,
                traffic_light_position: None,
            }),
            window_min_size: Some(size(px(1120.0), px(630.0))),
            ..Default::default()
        };

        let init_opts = startup_options.clone();
        if let Err(err) = cx.open_window(options, move |window, cx| {
            #[cfg(target_os = "windows")]
            apply_windows_window_icon(window);
            cx.new(|cx| LovelyPngApp::new(init_opts, window, cx))
        }) {
            eprintln!("LovelyPNG failed to open main window: {err}");
        }

        cx.activate(true);
    });
}

/// Explicitly applies BOTH DPI-aware `ICON_BIG` and `ICON_SMALL` from embedded icon resource ID `1`
/// to the live Win32 `HWND`. `gpui 0.2.2` registers a `WNDCLASSW` (which only sets `hIcon`, not
/// `hIconSm`), so sending `WM_SETICON` ensures razor-sharp dedicated multi-resolution frames across
/// the Windows Taskbar, Alt-Tab switcher, Task Manager, and Snap Assist.
#[cfg(target_os = "windows")]
fn apply_windows_window_icon(window: &gpui::Window) {
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};
    use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::HiDpi::{GetDpiForWindow, GetSystemMetricsForDpi};
    use windows::Win32::UI::WindowsAndMessaging::{
        GetSystemMetrics, ICON_BIG, ICON_SMALL, IMAGE_ICON, LR_SHARED, LoadImageW, SM_CXICON,
        SM_CXSMICON, SM_CYICON, SM_CYSMICON, SendMessageW, WM_SETICON,
    };
    use windows::core::PCWSTR;

    let Ok(window_handle) = HasWindowHandle::window_handle(window) else {
        return;
    };
    let RawWindowHandle::Win32(win32) = window_handle.as_raw() else {
        return;
    };
    let hwnd = HWND(win32.hwnd.get() as *mut core::ffi::c_void);

    unsafe {
        let Ok(module) = GetModuleHandleW(None) else {
            return;
        };
        let dpi = GetDpiForWindow(hwnd);
        let metric = |index| {
            if dpi > 0 {
                GetSystemMetricsForDpi(index, dpi)
            } else {
                GetSystemMetrics(index)
            }
        };

        let cx_big = metric(SM_CXICON);
        let cy_big = metric(SM_CYICON);
        if let Ok(h_big) = LoadImageW(
            Some(module.into()),
            PCWSTR(1 as _),
            IMAGE_ICON,
            cx_big,
            cy_big,
            LR_SHARED,
        ) {
            SendMessageW(
                hwnd,
                WM_SETICON,
                Some(WPARAM(ICON_BIG as usize)),
                Some(LPARAM(h_big.0 as isize)),
            );
        }

        let cx_sm = metric(SM_CXSMICON);
        let cy_sm = metric(SM_CYSMICON);
        if let Ok(h_sm) = LoadImageW(
            Some(module.into()),
            PCWSTR(1 as _),
            IMAGE_ICON,
            cx_sm,
            cy_sm,
            LR_SHARED,
        ) {
            SendMessageW(
                hwnd,
                WM_SETICON,
                Some(WPARAM(ICON_SMALL as usize)),
                Some(LPARAM(h_sm.0 as isize)),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cli_flags_and_positional_files() {
        let args = vec![
            "--sample".to_string(),
            "forensics_lab".to_string(),
            "--mode=expert".to_string(),
            "--theme".to_string(),
            "dark".to_string(),
            "--lang".to_string(),
            "en".to_string(),
            "--inspector".to_string(),
            "forensics".to_string(),
            "--compare=split".to_string(),
            "--overlay".to_string(),
            "bit0".to_string(),
            "demo.png".to_string(),
            "anim.apng".to_string(),
        ];
        let opts = parse_startup_options(args);
        assert_eq!(opts.samples, vec!["forensics_lab"]);
        assert_eq!(opts.mode, Some(WorkspaceMode::Expert));
        assert_eq!(opts.theme, Some(ThemeMode::Dark));
        assert_eq!(opts.lang, Some(Lang::En));
        assert_eq!(opts.inspector_tab, Some(ExpertInspectorTab::Forensics));
        assert_eq!(opts.compare_mode, Some(CompareMode::Split));
        assert_eq!(
            opts.overlay_mode,
            Some(CanvasOverlayMode::BitPlane { channel: 0, bit: 0 })
        );
        assert_eq!(
            opts.files,
            vec![PathBuf::from("demo.png"), PathBuf::from("anim.apng")]
        );
        assert!(!opts.auto_repair);
    }

    #[test]
    fn parses_repair_inspector_and_auto_repair_flags() {
        let args = vec![
            "--sample=corrupted_demo".to_string(),
            "--mode".to_string(),
            "expert".to_string(),
            "--inspector".to_string(),
            "repair".to_string(),
            "--auto-repair".to_string(),
        ];
        let opts = parse_startup_options(args);
        assert_eq!(opts.samples, vec!["corrupted_demo"]);
        assert_eq!(opts.mode, Some(WorkspaceMode::Expert));
        assert_eq!(opts.inspector_tab, Some(ExpertInspectorTab::Repair));
        assert!(opts.auto_repair);
    }
}
