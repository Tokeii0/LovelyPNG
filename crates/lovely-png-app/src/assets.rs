use std::borrow::Cow;

use gpui::{AssetSource, Result, SharedString};

use crate::components::IconName;

/// Zero-overhead compile-time embedded asset source for LovelyPNG's SVG icon kit.
pub struct LovelyAssets;

impl AssetSource for LovelyAssets {
    fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>> {
        let bytes: Option<&'static [u8]> = match path {
            "icons/sparkles.svg" => Some(include_bytes!("../assets/icons/sparkles.svg")),
            "icons/trash.svg" => Some(include_bytes!("../assets/icons/trash.svg")),
            "icons/eye.svg" => Some(include_bytes!("../assets/icons/eye.svg")),
            "icons/eye-off.svg" => Some(include_bytes!("../assets/icons/eye-off.svg")),
            "icons/alert-triangle.svg" => {
                Some(include_bytes!("../assets/icons/alert-triangle.svg"))
            }
            "icons/zap.svg" => Some(include_bytes!("../assets/icons/zap.svg")),
            "icons/check.svg" => Some(include_bytes!("../assets/icons/check.svg")),
            "icons/x.svg" => Some(include_bytes!("../assets/icons/x.svg")),
            "icons/info.svg" => Some(include_bytes!("../assets/icons/info.svg")),
            "icons/wrench.svg" => Some(include_bytes!("../assets/icons/wrench.svg")),
            "icons/ruler.svg" => Some(include_bytes!("../assets/icons/ruler.svg")),
            "icons/bandage.svg" => Some(include_bytes!("../assets/icons/bandage.svg")),
            "icons/scissors.svg" => Some(include_bytes!("../assets/icons/scissors.svg")),
            "icons/smartphone.svg" => Some(include_bytes!("../assets/icons/smartphone.svg")),
            "icons/magnet.svg" => Some(include_bytes!("../assets/icons/magnet.svg")),
            "icons/package.svg" => Some(include_bytes!("../assets/icons/package.svg")),
            "icons/sun.svg" => Some(include_bytes!("../assets/icons/sun.svg")),
            "icons/moon.svg" => Some(include_bytes!("../assets/icons/moon.svg")),
            "icons/palette.svg" => Some(include_bytes!("../assets/icons/palette.svg")),
            "icons/image.svg" => Some(include_bytes!("../assets/icons/image.svg")),
            "icons/printer.svg" => Some(include_bytes!("../assets/icons/printer.svg")),
            "icons/file-text.svg" => Some(include_bytes!("../assets/icons/file-text.svg")),
            "icons/grip-vertical.svg" => Some(include_bytes!("../assets/icons/grip-vertical.svg")),
            "icons/chevron-right.svg" => Some(include_bytes!("../assets/icons/chevron-right.svg")),
            "icons/chevron-down.svg" => Some(include_bytes!("../assets/icons/chevron-down.svg")),
            "icons/play.svg" => Some(include_bytes!("../assets/icons/play.svg")),
            "icons/pause.svg" => Some(include_bytes!("../assets/icons/pause.svg")),
            "icons/skip-back.svg" => Some(include_bytes!("../assets/icons/skip-back.svg")),
            "icons/skip-forward.svg" => Some(include_bytes!("../assets/icons/skip-forward.svg")),
            "icons/undo.svg" => Some(include_bytes!("../assets/icons/undo.svg")),
            "icons/redo.svg" => Some(include_bytes!("../assets/icons/redo.svg")),
            "icons/arrow-left-right.svg" => {
                Some(include_bytes!("../assets/icons/arrow-left-right.svg"))
            }
            "icons/layers.svg" => Some(include_bytes!("../assets/icons/layers.svg")),
            "icons/shield.svg" => Some(include_bytes!("../assets/icons/shield.svg")),
            "icons/scan.svg" => Some(include_bytes!("../assets/icons/scan.svg")),
            "icons/code.svg" => Some(include_bytes!("../assets/icons/code.svg")),
            "icons/home.svg" => Some(include_bytes!("../assets/icons/home.svg")),
            "icons/folder-open.svg" => Some(include_bytes!("../assets/icons/folder-open.svg")),
            "icons/download.svg" => Some(include_bytes!("../assets/icons/download.svg")),
            "icons/chevron-left.svg" => Some(include_bytes!("../assets/icons/chevron-left.svg")),
            "icons/lock.svg" => Some(include_bytes!("../assets/icons/lock.svg")),
            "icons/unlock.svg" => Some(include_bytes!("../assets/icons/unlock.svg")),
            "icons/settings.svg" => Some(include_bytes!("../assets/icons/settings.svg")),
            "icons/refresh-cw.svg" => Some(include_bytes!("../assets/icons/refresh-cw.svg")),
            "icons/external-link.svg" => Some(include_bytes!("../assets/icons/external-link.svg")),
            "icons/check-circle.svg" => Some(include_bytes!("../assets/icons/check-circle.svg")),
            "icons/search.svg" => Some(include_bytes!("../assets/icons/search.svg")),
            "icons/edit-3.svg" => Some(include_bytes!("../assets/icons/edit-3.svg")),
            "icons/activity.svg" => Some(include_bytes!("../assets/icons/activity.svg")),
            "icons/maximize-2.svg" => Some(include_bytes!("../assets/icons/maximize-2.svg")),
            "icons/cpu.svg" => Some(include_bytes!("../assets/icons/cpu.svg")),
            _ => None,
        };
        Ok(bytes.map(Cow::Borrowed))
    }

    fn list(&self, path: &str) -> Result<Vec<SharedString>> {
        if path.is_empty() || path == "icons" || path == "icons/" {
            Ok(IconName::ALL
                .iter()
                .map(|icon| SharedString::from(icon.path()))
                .collect())
        } else {
            Ok(Vec::new())
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn every_icon_variant_loads_valid_svg_bytes() {
        assert_eq!(IconName::ALL.len(), 51);

        let mut seen_paths = HashSet::new();
        for &variant in IconName::ALL {
            let path = variant.path();
            assert!(
                seen_paths.insert(path),
                "duplicate icon asset path: {path}"
            );

            let bytes = LovelyAssets
                .load(path)
                .expect("asset load should not error")
                .unwrap_or_else(|| panic!("missing embedded SVG asset for {variant:?} ({path})"));
            let text = std::str::from_utf8(bytes.as_ref())
                .unwrap_or_else(|e| panic!("non-UTF-8 SVG for {path}: {e}"));
            let trimmed = text.trim();

            assert!(
                trimmed.starts_with("<svg"),
                "{path} should start with <svg"
            );
            assert!(
                trimmed.ends_with("</svg>"),
                "{path} should end with </svg>"
            );
            assert!(
                trimmed.contains("viewBox=\"0 0 24 24\""),
                "{path} should declare 24x24 viewBox"
            );
            assert!(
                trimmed.contains("width=\"24\"") && trimmed.contains("height=\"24\""),
                "{path} should declare explicit 24x24 width/height for usvg sizing"
            );
            assert!(
                trimmed.contains("stroke=\"#000000\""),
                "{path} should use explicit opaque #000000 stroke for gpui alpha-mask tinting"
            );
            assert!(
                !trimmed.contains("currentColor"),
                "{path} should avoid currentColor in favor of explicit #000000"
            );
        }
    }

    #[test]
    fn list_returns_all_icons_and_unknown_path_returns_none() {
        let listed = LovelyAssets.list("icons").expect("list should succeed");
        assert_eq!(listed.len(), IconName::ALL.len());
        assert!(LovelyAssets.list("unknown").expect("list should succeed").is_empty());
        assert!(
            LovelyAssets
                .load("icons/does-not-exist.svg")
                .expect("missing asset should be Ok(None)")
                .is_none()
        );
    }
}
