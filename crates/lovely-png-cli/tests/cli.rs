use image::{Rgba, RgbaImage};
use serde_json::Value;
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

struct Case(PathBuf);
impl Case {
    fn new() -> Self {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "lovely-cli-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        let image = RgbaImage::from_fn(16, 16, |x, _| {
            Rgba([((0x4241u32 >> x) & 1) as u8, 2, 0, 255])
        });
        image.save(dir.join("in.png")).unwrap();
        Self(dir)
    }
    fn cmd(&self, args: &[&str]) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_lovelypng-cli"));
        cmd.current_dir(&self.0).args(args);
        cmd
    }
    fn run(&self, args: &[&str]) -> Output {
        self.cmd(args).output().unwrap()
    }
    fn json(&self, args: &[&str]) -> Value {
        let result = self.run(args);
        assert!(result.status.success(), "{args:?} {result:?}");
        serde_json::from_slice(&result.stdout).unwrap()
    }
    fn reject(&self, args: &[&str]) {
        let result = self.run(args);
        assert_eq!(result.status.code(), Some(1), "{args:?} {result:?}");
        assert!(serde_json::from_slice::<Value>(&result.stdout).unwrap()["error"].is_string());
    }
}
impl Drop for Case {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn help_and_errors() {
    let c = Case::new();
    for args in [&[][..], &["--help"], &["lsb", "-h"]] {
        let out = c.run(args);
        assert!(out.status.success());
        assert!(String::from_utf8(out.stdout)
            .unwrap()
            .contains("b1 = 1 lowest bit"));
    }
    for args in [
        &["scan"][..],
        &["decode", "missing.png"],
        &["scan", "--bogus", "in.png"],
        &["scan", "--deep=0", "in.png"],
        &["lsb", "in.png", "--max-bytes", "0"],
        &["lsb", "in.png", "b0,r"],
        &["lsb", "in.png", "b9,g"],
        &["lsb", "in.png", "b1,rr"],
        &["lsb", "in.png", "b1,r,no"],
        &["repair", "--out", "--compact", "in.png"],
        &["report", "--layout", "multi", "--out", "x", "in.png"],
    ] {
        c.reject(args);
    }
    let out = c.run(&["lsb", "--raw", "missing.png"]);
    assert!(!out.status.success() && out.stdout.is_empty());
    assert!(serde_json::from_slice::<Value>(&out.stderr).unwrap()["error"].is_string());
}

#[test]
fn lsb_count_packing_and_limits() {
    let c = Case::new();
    let result = c.json(&["lsb", "in.png", "b1,r,lsb,xy", "--max-bytes=2", "--compact"]);
    assert_eq!(result["text"], "AB");
    assert_eq!(
        c.run(&["lsb", "in.png", "b1,r,msb", "--max-bytes", "1", "--raw"])
            .stdout,
        [0x82]
    );
    c.json(&[
        "lsb",
        "in.png",
        "b2,g",
        "--max-bytes",
        "1",
        "--raw",
        "--out",
        "data.bin",
    ]);
    assert_eq!(fs::read(c.0.join("data.bin")).unwrap(), [0xaa]);
}

#[test]
fn no_overwrite_across_processes() {
    let c = Case::new();
    let args = [
        "lsb",
        "in.png",
        "b1,r",
        "--raw",
        "--out",
        "new/bits.bin",
        "--max-bytes",
        "2",
    ];
    let mut children: Vec<_> = (0..6)
        .map(|_| {
            c.cmd(&args)
                .stdout(std::process::Stdio::piped())
                .spawn()
                .unwrap()
        })
        .collect();
    let results: Vec<_> = children
        .iter_mut()
        .map(|child| child.wait().unwrap().code())
        .collect();
    assert_eq!(results.iter().filter(|s| **s == Some(0)).count(), 1);
    assert_eq!(fs::read(c.0.join("new/bits.bin")).unwrap(), b"AB");
    let original = fs::read(c.0.join("in.png")).unwrap();
    c.reject(&["lsb", "--raw", "in.png", "--out", "in.png"]);
    assert_eq!(fs::read(c.0.join("in.png")).unwrap(), original);
}

#[test]
fn scan_and_planes() {
    let c = Case::new();
    let result = c.json(&["scan", "--en", "in.png"]);
    assert_eq!(result["width"], 16);
    assert_eq!(result["structure"]["chunks"][0]["type"], "IHDR");
    assert!(result["authenticity"]["risk_score"].is_number());
    let files = c.json(&["planes", "in.png", "--out", "planes"]);
    assert_eq!(files["files"].as_array().unwrap().len(), 40);
    let red = image::open(c.0.join(files["files"][0].as_str().unwrap()))
        .unwrap()
        .to_rgba8();
    // The core renders inactive bits as a dark tint, not pure black.
    assert!(red.get_pixel(0, 0)[0] > 200 && red.get_pixel(1, 0)[0] < 50);
    c.reject(&["planes", "in.png", "--out", "planes"]);
}

#[test]
fn recover_png_dimensions_without_touching_original() {
    let c = Case::new();
    let mut bytes = fs::read(c.0.join("in.png")).unwrap();
    bytes[23] = 8;
    fs::write(c.0.join("bad.png"), &bytes).unwrap();
    let dims = c.json(&["height", "bad.png", "--out", "candidates"]);
    assert_eq!(dims["height"], 8);
    assert_eq!(dims["candidates"][0]["height"], 16);
    assert!(!dims["files"].as_array().unwrap().is_empty());
    c.json(&["repair", "bad.png", "--out", "ok.png"]);
    assert_eq!(
        image::image_dimensions(c.0.join("ok.png")).unwrap(),
        (16, 16)
    );
    assert_eq!(fs::read(c.0.join("bad.png")).unwrap(), bytes);
}

#[test]
fn both_report_layouts() {
    let c = Case::new();
    let args = [
        "report", "--layout", "single", "--out", "all.docx", "in.png", "in.png",
    ];
    assert_eq!(c.json(&args)["image_count"], 2);
    c.reject(&args);
    let reports = c.json(&[
        "report",
        "--en",
        "--layout=per-image",
        "--out",
        "reports",
        "--title",
        "local",
        "in.png",
        "in.png",
    ]);
    assert_eq!(reports["files"].as_array().unwrap().len(), 2);
    for path in [
        "all.docx",
        reports["files"][0].as_str().unwrap(),
        reports["files"][1].as_str().unwrap(),
    ] {
        let bytes = fs::read(c.0.join(path)).unwrap();
        assert!(bytes.starts_with(b"PK\x03\x04"));
        assert!(bytes.windows(17).any(|w| w == b"word/document.xml"));
    }
}

#[test]
fn deep_qr_and_finder_repair() {
    let c = Case::new();
    // Version 1 QR encoding LOCAL, one 21-bit integer per row.
    let rows = [
        2086015u32, 1067841, 1526621, 1530461, 1531741, 1069377, 2086271, 7168, 1144313, 499149,
        1366409, 1349408, 490100, 6952, 2085497, 1065181, 1529283, 1526211, 1527176, 1068841,
        2087543,
    ];
    for damaged in [false, true] {
        let img = RgbaImage::from_fn(116, 116, |x, y| {
            let (x, y) = ((x / 4) as i32 - 4, (y / 4) as i32 - 4);
            let finder = (y < 7 && !(7..14).contains(&x)) || (y >= 14 && x < 7);
            let dark = (0..21).contains(&x)
                && (0..21).contains(&y)
                && rows[y as usize] & (1 << (20 - x)) != 0;
            if damaged {
                if dark && !finder {
                    Rgba([0, 0, 0, 255])
                } else {
                    Rgba([255, 255, 255, 255])
                }
            } else {
                Rgba([128 + u8::from(dark), 128, 128, 255])
            }
        });
        img.save(c.0.join(if damaged { "broken.png" } else { "hidden.png" }))
            .unwrap();
    }
    let decoded = c.json(&["decode", "--deep", "hidden.png"]);
    assert_eq!(decoded["level"], "deep");
    assert_eq!(decoded["images"][0]["codes"][0]["text"], "LOCAL");
    let repair = c.json(&["qr-repair", "broken.png", "--out", "restored.png"]);
    assert_eq!(repair["codes"][0]["text"], "LOCAL");
}
