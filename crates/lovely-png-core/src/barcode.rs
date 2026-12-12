//! Barcode and 2D-code detection & decoding.
//!
//! Decoding is done by `rxing` (a pure-Rust port of ZXing), so every symbology it supports is
//! available: QR Code, Micro QR, rMQR, Data Matrix, Aztec, PDF417 and MaxiCode, plus the 1D
//! symbologies (Codabar, Code 39/93/128, EAN-8/13, ITF, Telepen, UPC-A/E, GS1 DataBar).
//!
//! A single decode of the raw pixels is rarely enough for challenge images, so a scan tries a
//! sequence of *variants* of the image until one decodes: the pixels as displayed, the same with
//! an added quiet zone, nearest-neighbour upscales for tiny codes and, at
//! [`BarcodeScanLevel::Deep`], single colour channels and every bit plane, which is how codes
//! hidden in the least significant bits are found. Each [`DecodedBarcode`] reports which variant
//! produced it and where the code sits in the original image.

use rxing::common::HybridBinarizer;
use rxing::{
    BarcodeFormat, BinaryBitmap, DecodeHints, Luma8Source, MultiFormatReader,
    RXingResultMetadataType, RXingResultMetadataValue, Reader,
};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::{Duration, Instant};

use crate::types::{NativeSampleBuffer, RgbaImageBuffer};

/// Longest side kept when scanning the displayed pixels at [`BarcodeScanLevel::Quick`].
const QUICK_MAX_SIDE: u32 = 1200;
/// Longest side kept for the displayed pixels at [`BarcodeScanLevel::Deep`].
const DEEP_MAX_SIDE: u32 = 1800;
/// Longest side kept for bit planes and channel views, which are tried many times over.
const PLANE_MAX_SIDE: u32 = 1100;
/// Variants whose short side is below this are also scanned after enlarging.
const TINY_VARIANT_SIDE: u32 = 300;
/// Enlargement applied to tiny bit planes, whose modules are single pixels.
const TINY_PLANE_UPSCALE: u32 = 4;
/// Deep scans stop starting new variants once this much time has passed.
const DEEP_BUDGET: Duration = Duration::from_secs(20);
/// Upper bound on the number of codes returned for one image.
const MAX_CODES: usize = 16;
/// Codes looked for in one variant before moving on (each code found is blanked out first).
const READS_PER_VARIANT: usize = 6;
/// Overlap between neighbouring crops of a large image.
const CROP_OVERLAP: f32 = 0.2;
/// Width of one module in the image produced by [`repair_qr_finder_patterns`].
const REPAIR_MODULE_PX: u32 = 8;

/// The 2D symbologies. They all carry strong error detection, so they can be trusted on noisy
/// bit planes where 1D readers would read noise as a barcode.
const TWO_D_FORMATS: [BarcodeFormat; 7] = [
    BarcodeFormat::QR_CODE,
    BarcodeFormat::MICRO_QR_CODE,
    BarcodeFormat::RECTANGULAR_MICRO_QR_CODE,
    BarcodeFormat::DATA_MATRIX,
    BarcodeFormat::AZTEC,
    BarcodeFormat::PDF_417,
    BarcodeFormat::MAXICODE,
];

/// How hard the scanner looks for codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BarcodeScanLevel {
    /// Codes visible in the image: the pixels as displayed, an added-quiet-zone retry and an
    /// enlargement for tiny codes. Fast enough to run automatically when an image is opened.
    Quick,
    /// Everything in [`BarcodeScanLevel::Quick`] plus single channels, every bit plane (which is
    /// how codes hidden in LSBs are found), full-resolution crops of large images and reading
    /// several codes from one image.
    Deep,
}

/// Where the pixels that produced a decode came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BarcodeSource {
    /// The image pixels as displayed (alpha composited over white).
    Pixels,
    /// The pixels with a white border added around the existing content, for codes that were
    /// cropped without their quiet zone.
    QuietZone,
    /// The pixels enlarged by nearest-neighbour scaling, for codes only a few pixels per module.
    Upscaled(u32),
    /// A region of a large image, decoded at its original resolution.
    Crop {
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
    /// One colour channel shown on its own (`0..=3` = R, G, B, A).
    Channel(u8),
    /// One bit of one channel (`bit 0` is the least significant bit). `native` is set when the
    /// bit was read from the file's own samples instead of the 8-bit rendering.
    BitPlane { channel: u8, bit: u8, native: bool },
}

impl BarcodeSource {
    pub fn label_zh(self) -> String {
        match self {
            BarcodeSource::Pixels => "原图像素".to_string(),
            BarcodeSource::QuietZone => "加白边后".to_string(),
            BarcodeSource::Upscaled(k) => format!("放大 {k} 倍后"),
            BarcodeSource::Crop {
                x,
                y,
                width,
                height,
            } => format!("区域 ({x}, {y}) {width}×{height}"),
            BarcodeSource::Channel(c) => format!("{} 通道", rgba_name(c)),
            BarcodeSource::BitPlane {
                channel,
                bit,
                native,
            } => {
                let label = if native {
                    format!("原生通道 {channel}")
                } else {
                    rgba_name(channel).into()
                };
                format!("位平面 {label}·bit{bit}")
            }
        }
    }

    pub fn label_en(self) -> String {
        match self {
            BarcodeSource::Pixels => "Image pixels".to_string(),
            BarcodeSource::QuietZone => "With added quiet zone".to_string(),
            BarcodeSource::Upscaled(k) => format!("Upscaled ×{k}"),
            BarcodeSource::Crop {
                x,
                y,
                width,
                height,
            } => format!("Crop ({x}, {y}) {width}×{height}"),
            BarcodeSource::Channel(c) => format!("{} channel", rgba_name(c)),
            BarcodeSource::BitPlane {
                channel,
                bit,
                native,
            } => {
                let label = if native {
                    format!("native {channel}")
                } else {
                    rgba_name(channel).into()
                };
                format!("Bit plane {label}·bit{bit}")
            }
        }
    }
}

fn rgba_name(channel: u8) -> &'static str {
    ["R", "G", "B", "A"]
        .get(channel as usize)
        .copied()
        .unwrap_or("?")
}

/// What a decoded code contains, inferred from its text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BarcodePayloadKind {
    Url,
    Wifi,
    Geo,
    Email,
    Phone,
    Sms,
    Contact,
    CalendarEvent,
    Text,
    /// Bytes that are not printable text, for example a file or a key.
    Binary,
}

impl BarcodePayloadKind {
    pub fn label_zh(self) -> &'static str {
        match self {
            BarcodePayloadKind::Url => "链接",
            BarcodePayloadKind::Wifi => "Wi-Fi 配置",
            BarcodePayloadKind::Geo => "地理位置",
            BarcodePayloadKind::Email => "邮件地址",
            BarcodePayloadKind::Phone => "电话号码",
            BarcodePayloadKind::Sms => "短信",
            BarcodePayloadKind::Contact => "联系人名片",
            BarcodePayloadKind::CalendarEvent => "日历事件",
            BarcodePayloadKind::Text => "文本",
            BarcodePayloadKind::Binary => "二进制数据",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            BarcodePayloadKind::Url => "Link",
            BarcodePayloadKind::Wifi => "Wi-Fi setup",
            BarcodePayloadKind::Geo => "Location",
            BarcodePayloadKind::Email => "Email address",
            BarcodePayloadKind::Phone => "Phone number",
            BarcodePayloadKind::Sms => "SMS",
            BarcodePayloadKind::Contact => "Contact card",
            BarcodePayloadKind::CalendarEvent => "Calendar event",
            BarcodePayloadKind::Text => "Text",
            BarcodePayloadKind::Binary => "Binary data",
        }
    }
}

/// One code found in an image.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecodedBarcode {
    /// Symbology name, for example `"QR Code"` or `"Code 128"`.
    pub format: String,
    /// Stable lowercase identifier of the symbology, for example `"qr_code"`.
    pub format_id: String,
    /// True for matrix and stacked symbologies (QR, Data Matrix, Aztec, PDF417, MaxiCode).
    pub is_2d: bool,
    /// Decoded text, exactly as read from the code.
    pub text: String,
    pub payload_kind: BarcodePayloadKind,
    /// Codeword bytes as reported by the decoder (these include mode and length headers).
    pub raw_bytes: Vec<u8>,
    /// Lowercase hex of [`DecodedBarcode::raw_bytes`], truncated to the first 64 bytes.
    pub raw_hex: String,
    /// The URL when [`DecodedBarcode::payload_kind`] is [`BarcodePayloadKind::Url`].
    pub url: Option<String>,
    /// Corner or anchor points of the code, in original-image pixels.
    pub points: Vec<(f32, f32)>,
    /// Bounding box `(x, y, width, height)` in original-image pixels, when the decoder located
    /// the code.
    pub bbox: Option<(f32, f32, f32, f32)>,
    /// True when the code is light-on-dark and was read from an inverted copy.
    pub inverted: bool,
    /// Which image variant decoded.
    pub source: BarcodeSource,
}

/// Symbologies the scanner can read, as `(name, is_2d)`.
pub fn supported_barcode_formats() -> &'static [(&'static str, bool)] {
    &[
        ("QR Code", true),
        ("Micro QR Code", true),
        ("rMQR (Rectangular Micro QR Code)", true),
        ("Data Matrix", true),
        ("Aztec", true),
        ("PDF417", true),
        ("MaxiCode", true),
        ("Code 128", false),
        ("Code 93", false),
        ("Code 39", false),
        ("Codabar", false),
        ("EAN-13", false),
        ("EAN-8", false),
        ("UPC-A", false),
        ("UPC-E", false),
        ("ITF", false),
        ("Telepen", false),
        ("GS1 DataBar", false),
        ("GS1 DataBar Expanded", false),
    ]
}

/// Check only finder geometry. Do not read the payload before user confirmation.
pub fn has_code_candidate(img: &RgbaImageBuffer) -> bool {
    use rxing::common::DetectorRXingResult;
    use rxing::qrcode::{
        cpp_port::detector::{DetectPureMQR, DetectPureRMQR},
        detector::FinderPatternFinder,
    };
    if !valid_image(img) {
        return false;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let (mut gray, _) = shrink_to(&to_gray(img), QUICK_MAX_SIDE);
        if gray.w.max(gray.h) < 100 {
            gray = upscale_nearest(&gray, 4);
        }
        for _ in 0..2 {
            let Ok(source) = Luma8Source::new_with_slice(&gray.data, gray.w, gray.h) else {
                return false;
            };
            let bitmap = BinaryBitmap::new(HybridBinarizer::new(source));
            let matrix = bitmap.get_black_matrix();
            if standalone_marker(matrix) {
                return true;
            }
            let mut finder = FinderPatternFinder::new(matrix);
            if finder.find(&DecodeHints::default()).is_ok()
                || DetectPureMQR(matrix).is_ok()
                || DetectPureRMQR(matrix).is_ok()
                || rxing::aztec::detector::Detector::new(matrix)
                    .detect_false()
                    .is_ok()
                || rxing::pdf417::detector::pdf_417_detector::detect(false, matrix)
                    .is_some_and(|rows| rows.iter().any(|r| r.iter().all(Option::is_some)))
            {
                return true;
            }
            // A rectangle alone isn't evidence of a Data Matrix. Require both the solid
            // L-shaped border and alternating clock tracks on the two opposite edges.
            if let Ok(dm) =
                rxing::datamatrix::detector::Detector::new(matrix).and_then(|d| d.detect())
            {
                let m = dm.getBits();
                let (w, h) = (m.width(), m.height());
                if (10..=144).contains(&w) && (8..=144).contains(&h) {
                    let valid_x = (0..w)
                        .filter(|&x| m.get(x, h - 1) && m.get(x, 0) == (x % 2 == 0))
                        .count();
                    let valid_y = (0..h)
                        .filter(|&y| m.get(0, y) && m.get(w - 1, y) == (y % 2 == 1))
                        .count();
                    if 10 * (valid_x + valid_y) >= 9 * (w + h) as usize {
                        return true;
                    }
                }
            }
            gray.data.iter_mut().for_each(|v| *v = 255 - *v);
        }
        false
    }))
    .unwrap_or(false)
}

/// Clean, axis-aligned symbols can be missed by photographic detectors. Check for a
/// Data Matrix clock border or a centered, six-ring MaxiCode target without reading data.
fn standalone_marker(m: &rxing::common::BitMatrix) -> bool {
    let Some([x, y, w, h]) = m.getEnclosingRectangle() else {
        return false;
    };
    if w < 10 || h < 8 || x + w > m.width() || y + h > m.height() {
        return false;
    }
    let changes = |line: &[bool]| line.windows(2).filter(|p| p[0] != p[1]).count();
    if (0..w).all(|i| m.get(x + i, y + h - 1)) && (0..h).all(|i| m.get(x, y + i)) {
        let nx = 1 + changes(&(0..w).map(|i| m.get(x + i, y)).collect::<Vec<_>>());
        let ny = 1 + changes(&(0..h).map(|i| m.get(x + w - 1, y + i)).collect::<Vec<_>>());
        if (10..=144).contains(&nx)
            && (8..=144).contains(&ny)
            && nx % 2 == 0
            && ny % 2 == 0
            && (w as f32 / nx as f32 - h as f32 / ny as f32).abs() < 1.0
        {
            return true;
        }
    }
    let (w, h) = (m.width() as i32, m.height() as i32);
    if w.min(h) < 80 || w.abs_diff(h) > w as u32 / 5 {
        return false;
    }
    let pitch = h as f32 / 37.;
    // The offset hexagonal rows shift the center by about half a cell.
    [-0.6, 0., 0.6].into_iter().any(|offset| {
        let cx = w / 2 + (pitch * offset).round() as i32;
        let center = m.get(cx as u32, (h / 2) as u32);
        (0..12)
            .filter(|&i| {
                let (sin, cos) = (i as f32 * std::f32::consts::PI / 6.).sin_cos();
                (1..=5).all(|n| {
                    let radius = (n as f32 + 0.25) * pitch;
                    let px = (cx + (cos * radius).round() as i32) as u32;
                    let py = (h / 2 + (sin * radius).round() as i32) as u32;
                    m.get(px, py) == (center == (n % 2 == 0))
                })
            })
            .count()
            >= 10
    })
}

fn valid_image(img: &RgbaImageBuffer) -> bool {
    let area = u64::from(img.width) * u64::from(img.height);
    img.width.min(img.height) >= 7 && area <= 64_000_000 && img.pixels.len() as u64 == area * 4
}

/// Decodes the codes visible in `img`. See [`scan_barcodes_native`] for 16-bit and palette images.
pub fn scan_barcodes(img: &RgbaImageBuffer, level: BarcodeScanLevel) -> Vec<DecodedBarcode> {
    scan_barcodes_native(img, None, level)
}

/// Decodes the codes in `img`, turning an unexpected failure of the decoder into an `Err` instead
/// of a panic, so it is safe to call from a worker thread. See [`scan_barcodes_native`].
pub fn scan_barcodes_safe(
    img: &RgbaImageBuffer,
    native: Option<&NativeSampleBuffer>,
    level: BarcodeScanLevel,
) -> Result<Vec<DecodedBarcode>, String> {
    catch_unwind(AssertUnwindSafe(|| {
        scan_barcodes_native(img, native, level)
    }))
    .map_err(|_| "The barcode decoder failed unexpectedly on this image".to_string())
}

/// Decodes every code found in `img`.
///
/// `native` supplies the file's own samples when they hold information the 8-bit rendering loses:
/// the low byte of 16-bit images and the palette index of 1/2/4-bit images. Pass `None` when it
/// is unavailable; bit planes then come from the 8-bit pixels.
pub fn scan_barcodes_native(
    img: &RgbaImageBuffer,
    native: Option<&NativeSampleBuffer>,
    level: BarcodeScanLevel,
) -> Vec<DecodedBarcode> {
    if !valid_image(img) {
        return Vec::new();
    }
    let deadline = Instant::now() + DEEP_BUDGET;
    let mut collector = Collector::default();
    let gray = to_gray(img);
    let max_side = if level == BarcodeScanLevel::Quick {
        QUICK_MAX_SIDE
    } else {
        DEEP_MAX_SIDE
    };
    let (base, shrink) = shrink_to(&gray, max_side);
    let pixel_variants = pixel_variants(&base, Map::IDENTITY.shrunk(shrink));

    // The displayed pixels always come first: a code you can see is the common case.
    if level == BarcodeScanLevel::Quick {
        for variant in &pixel_variants {
            for settings in [Settings::PLAIN, Settings::HARDER] {
                if run_variant(variant, settings, false, &mut collector) > 0 {
                    return collector.out;
                }
            }
        }
        return collector.out;
    }

    for settings in [Settings::HARDER, Settings::PURE] {
        for variant in &pixel_variants {
            if Instant::now() >= deadline {
                return collector.out;
            }
            run_variant(variant, settings, true, &mut collector);
        }
    }

    drop(pixel_variants);
    drop(base);
    // A code that is small inside a large photo disappears when the photo is shrunk, so large
    // images are also read region by region at full resolution.
    for variant in crop_variants(&gray) {
        if Instant::now() >= deadline || collector.out.len() >= MAX_CODES {
            break;
        }
        for settings in [Settings::HARDER, Settings::PURE] {
            if run_variant(&variant, settings, true, &mut collector) > 0 {
                break;
            }
        }
    }

    drop(gray);
    for variant in plane_variants(img, native) {
        if Instant::now() >= deadline || collector.out.len() >= MAX_CODES {
            break;
        }
        let settings = if variant.two_d_only {
            Settings::DEEP_2D
        } else {
            Settings::HARDER
        };
        run_variant(&variant, settings, true, &mut collector);
    }
    collector.out
}

/// Classifies the text of a decoded code.
pub fn classify_barcode_payload(text: &str) -> BarcodePayloadKind {
    let total = text.chars().count();
    if total == 0 {
        return BarcodePayloadKind::Text;
    }
    let printable = text.chars().filter(|c| !c.is_control()).count();
    if (printable as f32) < (total as f32) * 0.8 {
        return BarcodePayloadKind::Binary;
    }
    let lower = text.trim_start().to_ascii_lowercase();
    let starts = |prefixes: &[&str]| prefixes.iter().any(|p| lower.starts_with(p));
    if starts(&["http://", "https://", "www."]) {
        BarcodePayloadKind::Url
    } else if starts(&["wifi:"]) {
        BarcodePayloadKind::Wifi
    } else if starts(&["geo:"]) {
        BarcodePayloadKind::Geo
    } else if starts(&["mailto:"]) {
        BarcodePayloadKind::Email
    } else if starts(&["tel:"]) {
        BarcodePayloadKind::Phone
    } else if starts(&["sms:", "smsto:", "mms:"]) {
        BarcodePayloadKind::Sms
    } else if starts(&["mecard:"]) || lower.contains("begin:vcard") {
        BarcodePayloadKind::Contact
    } else if lower.contains("begin:vevent") {
        BarcodePayloadKind::CalendarEvent
    } else {
        BarcodePayloadKind::Text
    }
}

/// Copies the part of `img` around a decoded code, with a margin so the code's surroundings stay
/// visible. Returns the whole image when the code was not located.
pub fn crop_barcode_region(img: &RgbaImageBuffer, hit: &DecodedBarcode) -> RgbaImageBuffer {
    let Some((x, y, w, h)) = hit.bbox else {
        return img.clone();
    };
    let margin = (w.max(h) * 0.2).max(8.0);
    let x0 = (x - margin).max(0.0).floor() as u32;
    let y0 = (y - margin).max(0.0).floor() as u32;
    let x1 = (x + w + margin).min(img.width as f32).ceil() as u32;
    let y1 = (y + h + margin).min(img.height as f32).ceil() as u32;
    let (cw, ch) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
    if cw == 0 || ch == 0 || (cw == img.width && ch == img.height) {
        return img.clone();
    }
    let mut pixels = Vec::with_capacity(cw as usize * ch as usize * 4);
    for row in y0..y1 {
        let start = (row as usize * img.width as usize + x0 as usize) * 4;
        pixels.extend_from_slice(&img.pixels[start..start + cw as usize * 4]);
    }
    RgbaImageBuffer {
        width: cw,
        height: ch,
        pixels,
    }
}

/// The result of [`repair_qr_finder_patterns`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QrFinderRepair {
    /// The repaired black-and-white image, with a 4-module quiet zone.
    pub image: RgbaImageBuffer,
    /// What the repaired image decodes to; empty when the code is damaged beyond its finders.
    pub decoded: Vec<DecodedBarcode>,
    /// Estimated width of one module in the input image, in pixels.
    pub module_px: f32,
    pub mode: QrRepairMode,
}

/// How [`repair_qr_finder_patterns`] restored the finder patterns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum QrRepairMode {
    /// The input held the whole code with blank corners; finders were drawn over them.
    DrawnOnCorners,
    /// The input held the inner part of a code; a frame with the three finders was added around it.
    Framed { border_modules: u32 },
}

impl QrRepairMode {
    pub fn label_zh(self) -> &'static str {
        match self {
            QrRepairMode::DrawnOnCorners => "在三个角上补回定位符",
            QrRepairMode::Framed { .. } => "在外围加上带定位符的边框",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            QrRepairMode::DrawnOnCorners => "Finders drawn on the three corners",
            QrRepairMode::Framed { .. } => "Finder frame added around the image",
        }
    }
}

/// Rebuilds the finder patterns of a QR code whose three corner patterns are missing, then decodes
/// the result.
///
/// The module size is estimated from the lengths of the black and white runs in the image, and
/// both ways of losing the finders are tried: the code is complete but its corners are blank, or
/// the image is the inner part of a code. Each reconstruction is decoded and the first one that
/// reads is returned. When none reads, the most plausible reconstruction is still returned with an
/// empty [`QrFinderRepair::decoded`], so that it can be inspected or saved.
///
/// Returns `None` when the image has no dark pixels or is too small to contain a code.
pub fn repair_qr_finder_patterns(img: &RgbaImageBuffer) -> Option<QrFinderRepair> {
    if !valid_image(img) {
        return None;
    }
    let gray = to_gray(img);
    let (bw, bh, bits) = binarize(&gray, otsu_threshold(&gray));
    let (cx, cy, cw, ch) = dark_bbox(&bits, bw, bh)?;
    if cw < 7 || ch < 7 {
        return None;
    }
    let content = crop_bits(&bits, bw, cx, cy, cw, ch);
    if content.iter().all(|&bit| bit == 1) {
        return None;
    }

    // A reconstruction is only worth decoding when it turns the dark pixels into a code of a
    // valid size; the decoder confirms each one.
    let candidates = repair_candidates(&content, cw, ch);
    // Never expand arbitrary photo pixels into an unbounded module grid.
    let mut fallback: Option<QrFinderRepair> = None;
    for candidate in candidates.into_iter().take(24) {
        let RepairCandidate {
            module_px, mode, ..
        } = candidate;
        let (grid, width, height) =
            rebuild_with_finders(&bits, bw, bh, (cx, cy, cw, ch), candidate);
        let image = render_bits_as_rgba(&grid, width, height);
        let decoded = scan_barcodes(&image, BarcodeScanLevel::Quick)
            .into_iter()
            .filter(|hit| hit.format_id == "qr_code")
            .collect::<Vec<_>>();
        let repair = QrFinderRepair {
            image,
            decoded,
            module_px,
            mode,
        };
        if !repair.decoded.is_empty() {
            return Some(repair);
        }
        if fallback.is_none() {
            fallback = Some(repair);
        }
    }
    fallback
}

// ---------------------------------------------------------------------------
// Grayscale helpers
// ---------------------------------------------------------------------------

/// 8-bit luminance buffer.
#[derive(Clone)]
struct Gray {
    w: u32,
    h: u32,
    data: Vec<u8>,
}

/// Luminance of the image as displayed, with transparent pixels composited over white.
fn to_gray(img: &RgbaImageBuffer) -> Gray {
    let data = img.pixels.chunks_exact(4).map(luma).collect();
    Gray {
        w: img.width,
        h: img.height,
        data,
    }
}

fn luma(px: &[u8]) -> u8 {
    let alpha = px[3] as u32;
    let over_white = |c: u8| (c as u32 * alpha + 255 * (255 - alpha) + 127) / 255;
    let r = over_white(px[0]);
    let g = over_white(px[1]);
    let b = over_white(px[2]);
    ((r * 77 + g * 150 + b * 29) / 256) as u8
}

/// One channel of the image as displayed.
fn to_channel_gray(img: &RgbaImageBuffer, channel: usize) -> Gray {
    let data = img
        .pixels
        .chunks_exact(4)
        .map(|px| {
            let alpha = px[3] as u32;
            ((px[channel] as u32 * alpha + 255 * (255 - alpha) + 127) / 255) as u8
        })
        .collect();
    Gray {
        w: img.width,
        h: img.height,
        data,
    }
}

/// Area-averaged shrink so the longest side is at most `max_side`. Returns the input and `1.0`
/// when it already fits. The factor is the size of one result pixel relative to the input.
fn shrink_to(g: &Gray, max_side: u32) -> (Gray, f32) {
    let long = g.w.max(g.h);
    if long <= max_side {
        return (g.clone(), 1.0);
    }
    let factor = max_side as f32 / long as f32;
    let dw = ((g.w as f32 * factor).round() as u32).max(1) as usize;
    let dh = ((g.h as f32 * factor).round() as u32).max(1) as usize;
    let (sw, sh) = (g.w as usize, g.h as usize);
    let mut data = Vec::with_capacity(dw * dh);
    for y in 0..dh {
        let y0 = y * sh / dh;
        let y1 = ((y + 1) * sh / dh).max(y0 + 1);
        for x in 0..dw {
            let x0 = x * sw / dw;
            let x1 = ((x + 1) * sw / dw).max(x0 + 1);
            let mut sum = 0u64;
            for yy in y0..y1 {
                let row = yy * sw;
                sum += g.data[row + x0..row + x1]
                    .iter()
                    .map(|&v| v as u64)
                    .sum::<u64>();
            }
            data.push((sum / ((y1 - y0) * (x1 - x0)) as u64) as u8);
        }
    }
    (
        Gray {
            w: dw as u32,
            h: dh as u32,
            data,
        },
        factor,
    )
}

fn upscale_nearest(g: &Gray, k: u32) -> Gray {
    let (dw, dh) = (g.w * k, g.h * k);
    let mut data = Vec::with_capacity(dw as usize * dh as usize);
    for y in 0..dh {
        let row = (y / k) as usize * g.w as usize;
        data.extend((0..dw).map(|x| g.data[row + (x / k) as usize]));
    }
    Gray { w: dw, h: dh, data }
}

fn pad(g: &Gray, border: u32) -> Gray {
    let (dw, dh) = (g.w + 2 * border, g.h + 2 * border);
    let mut data = vec![255u8; dw as usize * dh as usize];
    for y in 0..g.h as usize {
        let src = y * g.w as usize;
        let dst = (y + border as usize) * dw as usize + border as usize;
        data[dst..dst + g.w as usize].copy_from_slice(&g.data[src..src + g.w as usize]);
    }
    Gray { w: dw, h: dh, data }
}

fn crop_gray(g: &Gray, x: u32, y: u32, w: u32, h: u32) -> Gray {
    let mut data = Vec::with_capacity(w as usize * h as usize);
    for row in y..y + h {
        let start = row as usize * g.w as usize + x as usize;
        data.extend_from_slice(&g.data[start..start + w as usize]);
    }
    Gray { w, h, data }
}

/// White border of about four modules for a variant whose short side is `short_side` pixels.
fn quiet_border(short_side: u32) -> u32 {
    (short_side / 10).clamp(10, 80)
}

/// Enlargement that brings a tiny variant's short side to a few hundred pixels.
fn tiny_upscale(short_side: u32) -> u32 {
    let k = (TINY_VARIANT_SIDE / short_side.max(1)).clamp(2, 8);
    if short_side.saturating_mul(k) < 64 {
        8
    } else {
        k
    }
}

/// Maps a point in a scan variant back to the original image.
#[derive(Debug, Clone, Copy)]
struct Map {
    /// Original-image pixels per variant pixel.
    scale: f32,
    /// Where the original image's origin sits, in variant pixels.
    ox: f32,
    oy: f32,
}

impl Map {
    const IDENTITY: Map = Map {
        scale: 1.0,
        ox: 0.0,
        oy: 0.0,
    };

    fn to_source(&self, x: f32, y: f32) -> (f32, f32) {
        ((x - self.ox) / self.scale, (y - self.oy) / self.scale)
    }

    /// Map of a variant obtained by adding `border` pixels on every side.
    fn padded(self, border: u32) -> Map {
        Map {
            scale: self.scale,
            ox: self.ox + border as f32,
            oy: self.oy + border as f32,
        }
    }

    /// Map of a variant enlarged `k` times with nearest-neighbour sampling.
    fn upscaled(self, k: u32) -> Map {
        Map {
            scale: self.scale * k as f32,
            ox: self.ox * k as f32,
            oy: self.oy * k as f32,
        }
    }

    /// Map of the region starting at variant pixel `(x, y)`.
    fn cropped(self, x: u32, y: u32) -> Map {
        Map {
            scale: self.scale,
            ox: self.ox - x as f32,
            oy: self.oy - y as f32,
        }
    }

    /// Map of a variant shrunk to `factor` of its size.
    fn shrunk(self, factor: f32) -> Map {
        Map {
            scale: self.scale * factor,
            ox: self.ox * factor,
            oy: self.oy * factor,
        }
    }
}

// ---------------------------------------------------------------------------
// Variants
// ---------------------------------------------------------------------------

/// One image handed to the decoder.
struct Variant {
    gray: Gray,
    map: Map,
    source: BarcodeSource,
    /// Bit planes and channel views are noisy, so only 2D symbologies are read from them.
    two_d_only: bool,
}

/// Decoder switches for one attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Settings {
    /// Spend more time looking for the code; needed for rotated and low-contrast codes.
    try_harder: bool,
    /// The image is exactly the code, with no quiet zone and nothing around it.
    pure: bool,
    /// Restrict decoding to the 2D symbologies.
    two_d_only: bool,
}

impl Settings {
    const PLAIN: Settings = Settings {
        try_harder: false,
        pure: false,
        two_d_only: false,
    };
    const HARDER: Settings = Settings {
        try_harder: true,
        pure: false,
        two_d_only: false,
    };
    const PURE: Settings = Settings {
        try_harder: true,
        pure: true,
        two_d_only: false,
    };
    const DEEP_2D: Settings = Settings {
        try_harder: true,
        pure: false,
        two_d_only: true,
    };
}

/// The displayed pixels: as they are, with a quiet zone, and enlarged when tiny.
fn pixel_variants(base: &Gray, map: Map) -> Vec<Variant> {
    let mut variants = Vec::new();
    let border = quiet_border(base.w.min(base.h));
    variants.push(Variant {
        gray: base.clone(),
        map,
        source: BarcodeSource::Pixels,
        two_d_only: false,
    });
    variants.push(Variant {
        gray: pad(base, border),
        map: map.padded(border),
        source: BarcodeSource::QuietZone,
        two_d_only: false,
    });
    let short = base.w.min(base.h);
    if short < TINY_VARIANT_SIDE && base.w.max(base.h) < 900 {
        let k = tiny_upscale(short).min(1800 / base.w.max(base.h));
        let enlarged = upscale_nearest(base, k);
        let map = map.upscaled(k);
        variants.push(Variant {
            gray: enlarged.clone(),
            map,
            source: BarcodeSource::Upscaled(k),
            two_d_only: false,
        });
        let border = quiet_border(short * k);
        variants.push(Variant {
            gray: pad(&enlarged, border),
            map: map.padded(border),
            source: BarcodeSource::Upscaled(k),
            two_d_only: false,
        });
    }
    variants
}

/// Offsets of the full-resolution regions that cover a side of `len` pixels with overlap.
fn crop_starts(len: u32) -> Vec<u32> {
    let step = (DEEP_MAX_SIDE as f32 * (1.0 - CROP_OVERLAP)) as u32;
    let mut starts = Vec::new();
    let mut start = 0;
    while start + DEEP_MAX_SIDE < len {
        starts.push(start);
        start += step;
    }
    starts.push(len.saturating_sub(DEEP_MAX_SIDE));
    starts
}

/// Overlapping full-resolution regions of an image too large to decode in one piece.
fn crop_variants(gray: &Gray) -> impl Iterator<Item = Variant> + '_ {
    let starts = if gray.w.max(gray.h) > DEEP_MAX_SIDE {
        crop_starts(gray.h)
    } else {
        Vec::new()
    };
    starts
        .into_iter()
        .flat_map(move |y| crop_starts(gray.w).into_iter().map(move |x| (x, y)))
        .map(move |(x, y)| {
            let (x1, y1) = (
                (x + DEEP_MAX_SIDE).min(gray.w),
                (y + DEEP_MAX_SIDE).min(gray.h),
            );
            Variant {
                gray: crop_gray(gray, x, y, x1 - x, y1 - y),
                map: Map::IDENTITY.cropped(x, y),
                source: BarcodeSource::Crop {
                    x,
                    y,
                    width: x1 - x,
                    height: y1 - y,
                },
                two_d_only: false,
            }
        })
}

/// Iterate over planes rather than retaining up to 64 full-size buffers. Check low bits of
/// every channel first, including native palette indices (not the palette-rendered colours).
fn plane_variants<'a>(
    img: &'a RgbaImageBuffer,
    native: Option<&'a NativeSampleBuffer>,
) -> impl Iterator<Item = Variant> + 'a {
    let samples = native.filter(|n| {
        n.width == img.width
            && n.height == img.height
            && (1..=4).contains(&n.channels_per_pixel)
            && n.samples.len() == img.pixels.len() / 4 * n.channels_per_pixel as usize
            && (matches!(n.bit_depth, 1 | 2 | 4 | 16) || n.color_type == crate::ColorType::Indexed)
    });
    let mut sources = Vec::new();
    for bit in 0..samples.map_or(8, |n| n.bit_depth) {
        for channel in 0..samples.map_or(4, |n| n.channels_per_pixel) {
            sources.push(BarcodeSource::BitPlane {
                channel,
                bit,
                native: samples.is_some(),
            });
        }
    }
    sources.extend((0..3).map(BarcodeSource::Channel));
    sources.into_iter().flat_map(move |source| {
        let plane = match source {
            BarcodeSource::Channel(ch) => to_channel_gray(img, ch as usize),
            BarcodeSource::BitPlane { channel, bit, .. } => {
                let binary = |v: u16| if v & (1 << bit) == 0 { 255 } else { 0 };
                let data = match samples {
                    Some(n) => n
                        .samples
                        .chunks_exact(n.channels_per_pixel as usize)
                        .map(|px| binary(px[channel as usize]))
                        .collect(),
                    None => img
                        .pixels
                        .chunks_exact(4)
                        .map(|px| binary(px[channel as usize] as u16))
                        .collect(),
                };
                Gray {
                    w: img.width,
                    h: img.height,
                    data,
                }
            }
            _ => unreachable!(),
        };
        let mut variants = Vec::with_capacity(2);
        if plane.data.iter().all(|&v| v == plane.data[0]) {
            return variants;
        }
        let (gray, factor) = if plane.w.max(plane.h) <= PLANE_MAX_SIDE {
            (plane, 1.)
        } else {
            shrink_to(&plane, PLANE_MAX_SIDE)
        };
        let map = Map::IDENTITY.shrunk(factor);
        if gray.w.min(gray.h) < TINY_VARIANT_SIDE && gray.w.max(gray.h) <= 450 {
            variants.push(Variant {
                gray: upscale_nearest(&gray, TINY_PLANE_UPSCALE),
                map: map.upscaled(TINY_PLANE_UPSCALE),
                source,
                two_d_only: true,
            });
        }
        variants.push(Variant {
            gray,
            map,
            source,
            two_d_only: true,
        });
        variants
    })
}

// ---------------------------------------------------------------------------
// Decoding
// ---------------------------------------------------------------------------

struct RawHit {
    text: String,
    raw: Vec<u8>,
    format: BarcodeFormat,
    points: Vec<(f32, f32)>,
    inverted: bool,
}

#[derive(Default)]
struct Collector {
    out: Vec<DecodedBarcode>,
}

impl Collector {
    /// Adds a code unless the same code was already reported from another variant. Returns
    /// whether it was added.
    fn push(&mut self, hit: DecodedBarcode) -> bool {
        let same_code = |a: (f32, f32, f32, f32), b: (f32, f32, f32, f32)| {
            let overlap_w = (a.0 + a.2).min(b.0 + b.2) - a.0.max(b.0);
            let overlap_h = (a.1 + a.3).min(b.1 + b.3) - a.1.max(b.1);
            if (a.2 * a.3).min(b.2 * b.3) == 0. {
                return overlap_w >= 0. && overlap_h >= -3.;
            }
            overlap_w > 0.
                && overlap_h > 0.
                && overlap_w * overlap_h > 0.3 * (a.2 * a.3).min(b.2 * b.3)
        };
        let duplicate = self.out.iter().any(|prev| {
            prev.format_id == hit.format_id
                && prev.text == hit.text
                && match (prev.bbox, hit.bbox) {
                    (Some(a), Some(b)) => same_code(a, b),
                    _ => true,
                }
        });
        if duplicate {
            return false;
        }
        self.out.push(hit);
        true
    }
}

fn format_info(format: &BarcodeFormat) -> (&'static str, &'static str, bool) {
    use BarcodeFormat::*;
    match format {
        AZTEC => ("Aztec", "aztec", true),
        CODABAR => ("Codabar", "codabar", false),
        CODE_39 => ("Code 39", "code_39", false),
        CODE_93 => ("Code 93", "code_93", false),
        CODE_128 => ("Code 128", "code_128", false),
        DATA_MATRIX => ("Data Matrix", "data_matrix", true),
        EAN_8 => ("EAN-8", "ean_8", false),
        EAN_13 => ("EAN-13", "ean_13", false),
        ITF => ("ITF", "itf", false),
        MAXICODE => ("MaxiCode", "maxicode", true),
        PDF_417 => ("PDF417", "pdf417", true),
        QR_CODE => ("QR Code", "qr_code", true),
        MICRO_QR_CODE => ("Micro QR Code", "micro_qr", true),
        RECTANGULAR_MICRO_QR_CODE => ("rMQR", "rmqr", true),
        RSS_14 => ("GS1 DataBar", "gs1_databar", false),
        RSS_EXPANDED => ("GS1 DataBar Expanded", "gs1_databar_expanded", false),
        TELEPEN => ("Telepen", "telepen", false),
        UPC_A => ("UPC-A", "upc_a", false),
        UPC_E => ("UPC-E", "upc_e", false),
        UPC_EAN_EXTENSION => ("UPC/EAN Extension", "upc_ean_extension", false),
        DXFilmEdge => ("DX Film Edge", "dx_film_edge", false),
        _ => ("Unknown", "unknown", false),
    }
}

/// Decodes one image, reading normal and inverted codes.
fn decode_gray(g: &Gray, settings: Settings) -> Option<RawHit> {
    if g.w < 7 || g.h < 7 {
        return None;
    }
    let binarizer = HybridBinarizer::new(Luma8Source::new_with_slice(&g.data, g.w, g.h).ok()?);
    let mut bitmap = BinaryBitmap::new(binarizer);
    let mut hints = DecodeHints::default();
    hints.TryHarder = Some(settings.try_harder);
    hints.AlsoInverted = Some(true);
    if settings.pure {
        hints.PureBarcode = Some(true);
    }
    if settings.two_d_only {
        hints.PossibleFormats = Some(TWO_D_FORMATS.iter().copied().collect::<HashSet<_>>());
    }
    let mut reader = MultiFormatReader::default();
    let result = reader.decode_with_hints(&mut bitmap, &hints).ok()?;
    let inverted = result
        .getRXingResultMetadata()
        .get(&RXingResultMetadataType::IS_INVERTED)
        .is_some_and(|value| matches!(value, RXingResultMetadataValue::IsInverted(true)));
    Some(RawHit {
        text: result.getText().to_string(),
        raw: result.getRawBytes().to_vec(),
        format: *result.getBarcodeFormat(),
        points: result.getPoints().iter().map(|p| (p.x, p.y)).collect(),
        inverted,
    })
}

/// Bounds of a set of points, as `(x, y, width, height)`.
fn bbox_of(points: &[(f32, f32)]) -> Option<(f32, f32, f32, f32)> {
    let &(first_x, first_y) = points.first()?;
    let (mut x0, mut y0, mut x1, mut y1) = (first_x, first_y, first_x, first_y);
    for &(x, y) in points {
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
    }
    Some((x0, y0, x1 - x0, y1 - y0))
}

/// Converts a hit on a variant into a code located in the original image.
fn to_decoded(hit: RawHit, map: &Map, source: BarcodeSource) -> DecodedBarcode {
    let (name, id, is_2d) = format_info(&hit.format);
    let points = hit
        .points
        .iter()
        .map(|&(x, y)| map.to_source(x, y))
        .collect::<Vec<_>>();
    let bbox = bbox_of(&points).map(|(x, y, w, h)| (x.max(0.0), y.max(0.0), w, h));
    let payload_kind = classify_barcode_payload(&hit.text);
    DecodedBarcode {
        format: name.to_string(),
        format_id: id.to_string(),
        is_2d,
        url: (payload_kind == BarcodePayloadKind::Url).then(|| hit.text.trim().to_string()),
        payload_kind,
        raw_hex: hex_preview(&hit.raw),
        raw_bytes: hit.raw,
        text: hit.text,
        points,
        bbox,
        inverted: hit.inverted,
        source,
    }
}

fn hex_preview(bytes: &[u8]) -> String {
    const MAX_BYTES: usize = 64;
    let shown = bytes.len().min(MAX_BYTES);
    let mut out = String::with_capacity(shown * 2 + 3);
    for byte in &bytes[..shown] {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    if bytes.len() > shown {
        out.push('…');
    }
    out
}

/// Reads codes from one variant, blanking out each code as it is found so the next one can be
/// read. Returns how many codes were added to `collector`.
fn run_variant(
    variant: &Variant,
    settings: Settings,
    multi: bool,
    collector: &mut Collector,
) -> usize {
    let mut work = std::borrow::Cow::Borrowed(&variant.gray);
    let mut added = 0;
    for _ in 0..if multi { READS_PER_VARIANT } else { 1 } {
        if collector.out.len() >= MAX_CODES {
            break;
        }
        let Some(hit) = decode_gray(&work, settings) else {
            break;
        };
        let Some(bbox) = bbox_of(&hit.points) else {
            // Some pure matrix decoders do not return locations, so no masking is possible.
            if format_info(&hit.format).2
                && collector.push(to_decoded(hit, &variant.map, variant.source))
            {
                added += 1;
            }
            break;
        };
        let is_2d = format_info(&hit.format).2;
        // 1D readers occasionally read texture as a barcode. A real code decodes the same way
        // when its surroundings are removed; a misread of texture almost never repeats.
        if !is_2d && !confirms_1d(&hit, bbox, &work) {
            break;
        }
        if collector.push(to_decoded(hit, &variant.map, variant.source)) {
            added += 1;
        }
        if !multi {
            break;
        }
        blank_region(work.to_mut(), bbox);
    }
    added
}

/// Re-reads a 1D code from a crop of just its surroundings.
fn confirms_1d(hit: &RawHit, bbox: (f32, f32, f32, f32), work: &Gray) -> bool {
    let (x, y, w, h) = bbox;
    let (mx, my) = (w * 0.5 + 4.0, h * 1.5 + 8.0);
    let x0 = (x - mx).max(0.0) as u32;
    let y0 = (y - my).max(0.0) as u32;
    let x1 = (x + w + mx).min(work.w as f32).ceil() as u32;
    let y1 = (y + h + my).min(work.h as f32).ceil() as u32;
    let (cw, ch) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
    if cw < 7 || ch < 7 {
        return false;
    }
    let crop = crop_gray(work, x0, y0, cw, ch);
    [Settings::PLAIN, Settings::HARDER]
        .into_iter()
        .any(|settings| {
            matches!(
                decode_gray(&crop, settings),
                Some(again) if again.text == hit.text
            )
        })
}

fn blank_region(g: &mut Gray, bbox: (f32, f32, f32, f32)) {
    let (x, y, w, h) = bbox;
    let margin = (w.max(h) * 0.15).max(4.0);
    let x0 = (x - margin).max(0.0) as u32;
    let y0 = (y - margin).max(0.0) as u32;
    let x1 = (x + w + margin).min(g.w as f32).ceil() as u32;
    let y1 = (y + h + margin).min(g.h as f32).ceil() as u32;
    for yy in y0..y1.min(g.h) {
        let row = yy as usize * g.w as usize;
        g.data[row + x0 as usize..row + x1.min(g.w) as usize].fill(255);
    }
}

// ---------------------------------------------------------------------------
// QR finder-pattern repair
// ---------------------------------------------------------------------------

/// Otsu's threshold: pixels at or below it count as dark.
fn otsu_threshold(g: &Gray) -> u8 {
    let mut hist = [0u64; 256];
    for &v in &g.data {
        hist[v as usize] += 1;
    }
    let total = g.data.len() as f64;
    let sum_all: f64 = (0..256).map(|i| i as f64 * hist[i] as f64).sum();
    let (mut sum_dark, mut count_dark) = (0.0f64, 0.0f64);
    let (mut best_variance, mut best_threshold) = (0.0f64, 127u8);
    for threshold in 0..256 {
        count_dark += hist[threshold] as f64;
        if count_dark == 0.0 {
            continue;
        }
        let count_light = total - count_dark;
        if count_light == 0.0 {
            break;
        }
        sum_dark += threshold as f64 * hist[threshold] as f64;
        let mean_dark = sum_dark / count_dark;
        let mean_light = (sum_all - sum_dark) / count_light;
        let variance = count_dark * count_light * (mean_dark - mean_light).powi(2);
        if variance > best_variance {
            best_variance = variance;
            best_threshold = threshold as u8;
        }
    }
    best_threshold
}

/// Thresholds an image into dark (`1`) and light (`0`) pixels.
fn binarize(g: &Gray, threshold: u8) -> (u32, u32, Vec<u8>) {
    let bits = g.data.iter().map(|&v| u8::from(v <= threshold)).collect();
    (g.w, g.h, bits)
}

/// Bounds of the dark pixels, as `(x, y, width, height)`.
fn dark_bbox(bits: &[u8], w: u32, h: u32) -> Option<(u32, u32, u32, u32)> {
    let (mut x0, mut y0) = (w, h);
    let (mut x1, mut y1) = (0, 0);
    for y in 0..h {
        let row = &bits[y as usize * w as usize..(y as usize + 1) * w as usize];
        if let Some(first) = row.iter().position(|&b| b == 1) {
            let last = row.iter().rposition(|&b| b == 1).unwrap_or(first);
            x0 = x0.min(first as u32);
            x1 = x1.max(last as u32);
            y0 = y0.min(y);
            y1 = y1.max(y);
        }
    }
    (x1 >= x0 && y1 >= y0).then(|| (x0, y0, x1 - x0 + 1, y1 - y0 + 1))
}

fn crop_bits(bits: &[u8], stride: u32, x: u32, y: u32, w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(w as usize * h as usize);
    for row in y..y + h {
        let start = row as usize * stride as usize + x as usize;
        out.extend_from_slice(&bits[start..start + w as usize]);
    }
    out
}

/// Module widths, most plausible first, from the lengths of the runs of equal colour.
///
/// In a code, the most frequent run of one colour is a single module.
fn module_size_candidates(content: &[u8], w: u32, h: u32) -> Vec<f32> {
    const MAX_RUN: usize = 48;
    let (w, h) = (w as usize, h as usize);
    if w < 2 || h < 2 {
        return vec![1.0];
    }
    let mut hist = [0u64; MAX_RUN + 1];
    let mut count_runs = |length: usize, at: &dyn Fn(usize) -> usize| {
        let mut run = 1;
        for i in 1..length {
            if content[at(i)] == content[at(i - 1)] {
                run += 1;
            } else {
                if run <= MAX_RUN {
                    hist[run] += 1;
                }
                run = 1;
            }
        }
    };
    for y in 0..h {
        count_runs(w, &|x| y * w + x);
    }
    for x in 0..w {
        count_runs(h, &|y| y * w + x);
    }
    let mode = (1..=MAX_RUN).max_by_key(|&run| hist[run]).unwrap_or(1) as f32;
    let mut candidates = Vec::new();
    for delta in [0.0, 0.5, -0.5, 1.0, -1.0] {
        let size = mode + delta;
        if size >= 1.0 && !candidates.contains(&size) {
            candidates.push(size);
        }
    }
    candidates
}

/// Whether a side of `modules` modules is that of a QR code (21, 25, … up to 177).
fn is_qr_side(modules: f32) -> bool {
    let rounded = modules.round();
    (21.0..=177.0).contains(&rounded)
        && (rounded - 17.0) % 4.0 == 0.0
        && (modules - rounded).abs() < 0.2
}

/// One way of rebuilding a code's finder patterns.
#[derive(Debug, Clone, Copy)]
struct RepairCandidate {
    /// Width of one module in the input image, in pixels.
    module_px: f32,
    /// Modules by which the code extends past the dark pixels on the left, top, right and bottom.
    inset: (u32, u32, u32, u32),
    mode: QrRepairMode,
}

/// The most a code's border can lie beyond its outermost dark module.
const MAX_INSET_MODULES: u32 = 2;

/// The reconstructions worth decoding, most plausible first.
///
/// The dark pixels of a code do not always reach its border, because the outer row of data
/// modules can happen to be all light. So a code may extend up to [`MAX_INSET_MODULES`] modules
/// past the dark pixels on each side. A QR code is square with 17 + 4 × version modules per
/// side, which leaves few combinations.
fn repair_candidates(content: &[u8], content_w: u32, content_h: u32) -> Vec<RepairCandidate> {
    let mut candidates = Vec::new();
    for module_px in module_size_candidates(content, content_w, content_h) {
        let (span_x, span_y) = (content_w as f32 / module_px, content_h as f32 / module_px);
        for left in 0..=MAX_INSET_MODULES {
            for right in 0..=MAX_INSET_MODULES {
                let side = span_x + (left + right) as f32;
                if !is_qr_side(side) {
                    continue;
                }
                for top in 0..=MAX_INSET_MODULES {
                    for bottom in 0..=MAX_INSET_MODULES {
                        if (span_y + (top + bottom) as f32).round() == side.round() {
                            candidates.push(RepairCandidate {
                                module_px,
                                inset: (left, top, right, bottom),
                                mode: QrRepairMode::DrawnOnCorners,
                            });
                        }
                    }
                }
            }
        }
        for border_modules in [7u32, 8u32] {
            let framed = 2.0 * border_modules as f32;
            if is_qr_side(span_x + framed) && (span_x - span_y).abs() < 0.2 {
                candidates.push(RepairCandidate {
                    module_px,
                    inset: (0, 0, 0, 0),
                    mode: QrRepairMode::Framed { border_modules },
                });
            }
        }
    }
    // Codes that extend least past their dark pixels are the most plausible.
    candidates.sort_by_key(|candidate| {
        candidate.inset.0 + candidate.inset.1 + candidate.inset.2 + candidate.inset.3
    });
    candidates
}

/// Builds the black-and-white image of a reconstruction: the code's modules sampled from the
/// image, the three finder patterns drawn on it and a quiet zone around it. Returns the image as
/// dark/light bits and its size in modules.
///
/// `dark` is the bounding box `(x, y, width, height)` of the image's dark pixels.
fn rebuild_with_finders(
    bits: &[u8],
    bits_w: u32,
    bits_h: u32,
    dark: (u32, u32, u32, u32),
    candidate: RepairCandidate,
) -> (Vec<u8>, u32, u32) {
    const QUIET: u32 = 4;
    let RepairCandidate {
        module_px,
        inset,
        mode,
    } = candidate;
    let (dx, dy, dw, dh) = dark;
    // Where the code's top-left module starts, how many modules it has, and how far the dark
    // pixels sit from the edge of the area the finders are drawn in.
    let (origin_x, origin_y, cols, rows, border) = match mode {
        QrRepairMode::DrawnOnCorners => {
            let side = (dw as f32 / module_px).round() as u32 + inset.0 + inset.2;
            (
                dx as f32 - inset.0 as f32 * module_px,
                dy as f32 - inset.1 as f32 * module_px,
                side,
                side,
                0,
            )
        }
        QrRepairMode::Framed { border_modules } => (
            dx as f32,
            dy as f32,
            (dw as f32 / module_px).round().max(1.0) as u32,
            (dh as f32 / module_px).round().max(1.0) as u32,
            border_modules,
        ),
    };
    let (inner_w, inner_h) = (cols + 2 * border, rows + 2 * border);
    let (width, height) = (inner_w + 2 * QUIET, inner_h + 2 * QUIET);
    let mut grid = vec![0u8; (width * height) as usize];

    // Each module takes the colour held by most of its pixels. Modules outside the image are light.
    for my in 0..rows {
        for mx in 0..cols {
            let (x0, y0) = (
                origin_x + mx as f32 * module_px,
                origin_y + my as f32 * module_px,
            );
            let (x1, y1) = (x0 + module_px, y0 + module_px);
            let px0 = x0.floor().clamp(0.0, bits_w as f32) as u32;
            let px1 = x1.floor().clamp(0.0, bits_w as f32) as u32;
            let py0 = y0.floor().clamp(0.0, bits_h as f32) as u32;
            let py1 = y1.floor().clamp(0.0, bits_h as f32) as u32;
            let (mut dark, mut total) = (0usize, 0usize);
            for y in py0..py1 {
                for x in px0..px1 {
                    dark += bits[y as usize * bits_w as usize + x as usize] as usize;
                    total += 1;
                }
            }
            let is_dark = total > 0 && dark * 2 >= total;
            let gx = mx + border + QUIET;
            let gy = my + border + QUIET;
            grid[(gy * width + gx) as usize] = u8::from(is_dark);
        }
    }

    // The separator is the light ring around each finder pattern.
    let corners = [
        (QUIET, QUIET),
        (QUIET + inner_w - 7, QUIET),
        (QUIET, QUIET + inner_h - 7),
    ];
    for &(fx, fy) in &corners {
        for y in fy - 1..=fy + 7 {
            grid[(y * width + fx - 1) as usize..(y * width + fx + 8) as usize].fill(0);
        }
    }
    for &(fx, fy) in &corners {
        for j in 0..7 {
            for i in 0..7 {
                let dark = i == 0
                    || i == 6
                    || j == 0
                    || j == 6
                    || ((2..=4).contains(&i) && (2..=4).contains(&j));
                grid[(fy + j) as usize * width as usize + (fx + i) as usize] = u8::from(dark);
            }
        }
    }
    (grid, width, height)
}

/// Renders dark/light bits as a black-and-white image with [`REPAIR_MODULE_PX`] pixels per bit.
fn render_bits_as_rgba(bits: &[u8], width: u32, height: u32) -> RgbaImageBuffer {
    let (out_w, out_h) = (width * REPAIR_MODULE_PX, height * REPAIR_MODULE_PX);
    let mut pixels = Vec::with_capacity(out_w as usize * out_h as usize * 4);
    for y in 0..out_h {
        let row = (y / REPAIR_MODULE_PX) as usize * width as usize;
        for x in 0..out_w {
            let shade = if bits[row + (x / REPAIR_MODULE_PX) as usize] == 1 {
                0
            } else {
                255
            };
            pixels.extend_from_slice(&[shade, shade, shade, 255]);
        }
    }
    RgbaImageBuffer {
        width: out_w,
        height: out_h,
        pixels,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ColorType;
    use rxing::{EncodeHints, MultiFormatWriter, Writer};

    /// Encodes `text` as a QR code and returns its modules (`true` = dark), without quiet zone.
    fn qr_modules(text: &str) -> Vec<Vec<bool>> {
        let hints = EncodeHints {
            Margin: Some("0".to_string()),
            ..Default::default()
        };
        let matrix = MultiFormatWriter
            .encode_with_hints(text, &BarcodeFormat::QR_CODE, 0, 0, &hints)
            .expect("encode test code");
        let width = (0..)
            .take_while(|&x| matrix.try_get(x, 0).is_some())
            .count();
        let height = (0..)
            .take_while(|&y| matrix.try_get(0, y).is_some())
            .count();
        (0..height)
            .map(|y| (0..width).map(|x| matrix.get(x as u32, y as u32)).collect())
            .collect()
    }

    /// Draws modules with `scale` pixels per module and a quiet zone of `quiet` modules.
    fn render_modules(
        modules: &[Vec<bool>],
        scale: u32,
        quiet: u32,
        dark: [u8; 3],
        light: [u8; 3],
    ) -> RgbaImageBuffer {
        let n = modules.len() as u32;
        let side = (n + 2 * quiet) * scale;
        let mut pixels = Vec::with_capacity(side as usize * side as usize * 4);
        for y in 0..side {
            for x in 0..side {
                let (mx, my) = (x / scale, y / scale);
                let in_code = mx >= quiet && my >= quiet && mx < quiet + n && my < quiet + n;
                let is_dark = in_code && modules[(my - quiet) as usize][(mx - quiet) as usize];
                let c = if is_dark { dark } else { light };
                pixels.extend_from_slice(&[c[0], c[1], c[2], 255]);
            }
        }
        RgbaImageBuffer {
            width: side,
            height: side,
            pixels,
        }
    }

    /// Small deterministic generator, so noisy test images are the same on every run.
    struct Rng(u64);

    impl Rng {
        fn byte(&mut self) -> u8 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) as u8
        }
    }

    const BLACK: [u8; 3] = [0, 0, 0];
    const WHITE: [u8; 3] = [255, 255, 255];

    #[test]
    fn prompt_checks_finders_without_a_payload() {
        let image = render_modules(&qr_modules("prompt"), 4, 4, BLACK, WHITE);
        assert!(has_code_candidate(&image));
        assert!(has_code_candidate(&render_modules(
            &qr_modules("test"),
            1,
            4,
            WHITE,
            BLACK
        )));
        let blank = RgbaImageBuffer::new_transparent(50, 50);
        assert!(!has_code_candidate(&blank));
    }

    #[test]
    fn repair_is_bounded_and_tolerates_outside_cells() {
        let mut image = RgbaImageBuffer::new_transparent(1024, 1024);
        image.pixels.fill(0);
        for p in image.pixels.chunks_exact_mut(4) {
            p[3] = 255;
        }
        assert!(repair_qr_finder_patterns(&image).is_none());
        let (_, w, h) = rebuild_with_finders(
            &[0; 400],
            20,
            20,
            (0, 0, 20, 20),
            RepairCandidate {
                module_px: 1.,
                inset: (0, 0, 1, 1),
                mode: QrRepairMode::DrawnOnCorners,
            },
        );
        assert_eq!((w, h), (29, 29));
    }

    #[test]
    fn quick_scan_reads_a_visible_qr_code() {
        let img = render_modules(&qr_modules("flag{lovely_png}"), 6, 4, BLACK, WHITE);
        let hits = scan_barcodes(&img, BarcodeScanLevel::Quick);
        assert_eq!(hits.len(), 1, "{hits:#?}");
        assert_eq!(hits[0].text, "flag{lovely_png}");
        assert_eq!(hits[0].format_id, "qr_code");
        assert!(hits[0].is_2d);
        assert!(!hits[0].inverted);
        assert_eq!(hits[0].payload_kind, BarcodePayloadKind::Text);
        // The code covers 21 of the 29 modules, so its box must cover most of the image.
        let (_, _, w, _) = hits[0].bbox.expect("located");
        assert!(w > img.width as f32 * 0.6, "bbox {:?}", hits[0].bbox);
    }

    #[test]
    fn quick_scan_reads_an_inverted_qr_code() {
        let img = render_modules(&qr_modules("https://example.com/ctf"), 6, 4, WHITE, BLACK);
        let hits = scan_barcodes(&img, BarcodeScanLevel::Quick);
        assert_eq!(hits.len(), 1, "{hits:#?}");
        assert_eq!(hits[0].text, "https://example.com/ctf");
        assert!(hits[0].inverted);
        assert_eq!(hits[0].payload_kind, BarcodePayloadKind::Url);
        assert_eq!(hits[0].url.as_deref(), Some("https://example.com/ctf"));
    }

    #[test]
    fn quick_scan_reads_a_tiny_qr_code() {
        // One pixel per module: 21 modules plus a 4-module quiet zone.
        let img = render_modules(&qr_modules("tiny"), 1, 4, BLACK, WHITE);
        assert_eq!((img.width, img.height), (29, 29));
        let hits = scan_barcodes(&img, BarcodeScanLevel::Quick);
        assert_eq!(hits.len(), 1, "{hits:#?}");
        assert_eq!(hits[0].text, "tiny");
    }

    #[test]
    fn quick_scan_reads_a_qr_code_without_quiet_zone() {
        let img = render_modules(&qr_modules("no quiet zone"), 6, 0, BLACK, WHITE);
        let hits = scan_barcodes(&img, BarcodeScanLevel::Quick);
        assert_eq!(hits.len(), 1, "{hits:#?}");
        assert_eq!(hits[0].text, "no quiet zone");
    }

    #[test]
    fn quick_scan_reads_data_matrix_and_aztec() {
        for (text, format, id) in [
            (
                "flag{data_matrix}",
                BarcodeFormat::DATA_MATRIX,
                "data_matrix",
            ),
            ("flag{aztec}", BarcodeFormat::AZTEC, "aztec"),
        ] {
            let matrix = MultiFormatWriter
                .encode_with_hints(text, &format, 0, 0, &EncodeHints::default())
                .expect("encode test code");
            let width = (0..)
                .take_while(|&x| matrix.try_get(x, 0).is_some())
                .count();
            let height = (0..)
                .take_while(|&y| matrix.try_get(0, y).is_some())
                .count();
            let mut img = RgbaImageBuffer {
                width: width as u32,
                height: height as u32,
                pixels: Vec::new(),
            };
            for y in 0..height {
                for x in 0..width {
                    let shade = if matrix.get(x as u32, y as u32) {
                        0
                    } else {
                        255
                    };
                    img.pixels.extend_from_slice(&[shade, shade, shade, 255]);
                }
            }
            let hits = scan_barcodes(&img, BarcodeScanLevel::Quick);
            assert_eq!(hits.len(), 1, "{id}: {hits:#?}");
            assert_eq!(hits[0].text, text, "{id}");
            assert_eq!(hits[0].format_id, id);
        }
    }

    #[test]
    fn quick_scan_finds_no_code_in_a_plain_image() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let mut img = RgbaImageBuffer {
            width: 640,
            height: 480,
            pixels: Vec::new(),
        };
        for y in 0..480u32 {
            for x in 0..640u32 {
                let base = ((x * 255 / 639) as u16 + (y * 60 / 479) as u16) as u8;
                img.pixels
                    .extend_from_slice(&[base, base / 2, rng.byte(), 255]);
            }
        }
        assert!(scan_barcodes(&img, BarcodeScanLevel::Quick).is_empty());
    }

    #[test]
    fn deep_scan_finds_a_qr_code_hidden_in_the_least_significant_bit() {
        let modules = qr_modules("flag{in_lsb}");
        let (n, margin) = (modules.len(), 20);
        let side = n + 2 * margin;
        let mut rng = Rng(0x1234_5678_9ABC_DEF0);
        let mut img = RgbaImageBuffer {
            width: side as u32,
            height: side as u32,
            pixels: Vec::new(),
        };
        for y in 0..side {
            for x in 0..side {
                let (g, b) = (rng.byte(), rng.byte());
                let mut r = rng.byte();
                let in_code = x >= margin && y >= margin && x < margin + n && y < margin + n;
                let dark = in_code && modules[y - margin][x - margin];
                // The code lives in bit 0 of red only; nothing of it is visible.
                r = if dark { r | 1 } else { r & 0xFE };
                img.pixels.extend_from_slice(&[r, g, b, 255]);
            }
        }
        assert!(scan_barcodes(&img, BarcodeScanLevel::Quick).is_empty());
        let hits = scan_barcodes(&img, BarcodeScanLevel::Deep);
        assert!(
            hits.iter().any(|hit| hit.text == "flag{in_lsb}"
                && matches!(
                    hit.source,
                    BarcodeSource::BitPlane {
                        channel: 0,
                        bit: 0,
                        ..
                    }
                )),
            "{hits:#?}"
        );
    }

    #[test]
    fn deep_scan_reads_two_codes_from_one_image() {
        let (first, second) = (qr_modules("first code"), qr_modules("second code"));
        let (scale, gap) = (4u32, 12u32);
        let left = render_modules(&first, scale, gap, BLACK, WHITE);
        let right = render_modules(&second, scale, gap, BLACK, WHITE);
        // Place the second code to the right of the first.
        let row = left.width as usize * 4;
        let pixels = left
            .pixels
            .chunks_exact(row)
            .zip(right.pixels.chunks_exact(row))
            .flat_map(|(l, r)| l.iter().chain(r))
            .copied()
            .collect();
        let img = RgbaImageBuffer {
            width: left.width * 2,
            height: left.height,
            pixels,
        };
        let hits = scan_barcodes(&img, BarcodeScanLevel::Deep);
        let texts: Vec<&str> = hits.iter().map(|hit| hit.text.as_str()).collect();
        assert!(
            texts.contains(&"first code") && texts.contains(&"second code"),
            "{texts:?}"
        );
    }

    #[test]
    fn deep_scan_reads_bit_planes_of_16_bit_samples() {
        // A code stored in the low bit of 16-bit samples is invisible in the 8-bit rendering.
        let modules = qr_modules("flag{16bit}");
        let (n, quiet) = (modules.len(), 4);
        let side = (n + 2 * quiet) as u32;
        let img = RgbaImageBuffer {
            width: side,
            height: side,
            pixels: vec![255; side as usize * side as usize * 4],
        };
        let samples = (0..side * side)
            .map(|i| {
                let (x, y) = ((i % side) as usize, (i / side) as usize);
                let in_code = x >= quiet && y >= quiet && x < quiet + n && y < quiet + n;
                u16::from(in_code && modules[y - quiet][x - quiet])
            })
            .collect();
        let native = NativeSampleBuffer {
            width: side,
            height: side,
            color_type: ColorType::Grayscale,
            bit_depth: 16,
            channels_per_pixel: 1,
            samples,
        };
        assert!(scan_barcodes(&img, BarcodeScanLevel::Deep).is_empty());
        let hits = scan_barcodes_native(&img, Some(&native), BarcodeScanLevel::Deep);
        assert!(
            hits.iter().any(|hit| hit.text == "flag{16bit}"
                && matches!(
                    hit.source,
                    BarcodeSource::BitPlane {
                        native: true,
                        bit: 0,
                        ..
                    }
                )),
            "{hits:#?}"
        );
    }

    #[test]
    fn deep_scan_finds_a_small_code_inside_a_large_image() {
        let modules = qr_modules("flag{far_away}");
        let (n, scale) = (modules.len() as u32, 4);
        let (width, height) = (2600u32, 2400u32);
        let (code_x, code_y) = (2150u32, 1900u32);
        let mut rng = Rng(0x0DDB_10CA_5EED_1234);
        let mut img = RgbaImageBuffer {
            width,
            height,
            pixels: Vec::new(),
        };
        for y in 0..height {
            for x in 0..width {
                let in_code =
                    x >= code_x && y >= code_y && x < code_x + n * scale && y < code_y + n * scale;
                let shade = if in_code {
                    if modules[((y - code_y) / scale) as usize][((x - code_x) / scale) as usize] {
                        0
                    } else {
                        255
                    }
                } else {
                    rng.byte()
                };
                img.pixels.extend_from_slice(&[shade, shade, shade, 255]);
            }
        }
        let hits = scan_barcodes(&img, BarcodeScanLevel::Deep);
        assert!(
            hits.iter().any(|hit| hit.text == "flag{far_away}"),
            "{hits:#?}"
        );
    }

    #[test]
    fn repair_restores_missing_finder_patterns() {
        let modules = qr_modules("flag{no_finders}");
        let (n, scale, quiet) = (modules.len() as u32, 4, 2);
        let mut img = render_modules(&modules, scale, quiet, BLACK, WHITE);
        let white = |img: &mut RgbaImageBuffer, mx: u32, my: u32| {
            for y in (quiet + my) * scale..(quiet + my + 7) * scale {
                for x in (quiet + mx) * scale..(quiet + mx + 7) * scale {
                    let i = (y * img.width + x) as usize * 4;
                    img.pixels[i..i + 4].copy_from_slice(&[255, 255, 255, 255]);
                }
            }
        };
        for (mx, my) in [(0, 0), (n - 7, 0), (0, n - 7)] {
            white(&mut img, mx, my);
        }
        assert!(scan_barcodes(&img, BarcodeScanLevel::Quick).is_empty());

        let repair = repair_qr_finder_patterns(&img).expect("repair");
        assert_eq!(repair.mode, QrRepairMode::DrawnOnCorners);
        assert_eq!(repair.module_px, scale as f32);
        assert_eq!(repair.decoded.len(), 1, "{:#?}", repair.decoded);
        assert_eq!(repair.decoded[0].text, "flag{no_finders}");
    }

    #[test]
    fn repair_gives_up_on_a_blank_image() {
        let img = RgbaImageBuffer {
            width: 40,
            height: 40,
            pixels: vec![255; 40 * 40 * 4],
        };
        assert!(repair_qr_finder_patterns(&img).is_none());
    }

    #[test]
    fn classifies_payloads() {
        for (text, kind) in [
            ("https://a.test/x", BarcodePayloadKind::Url),
            ("WIFI:T:WPA;S:name;P:pw;;", BarcodePayloadKind::Wifi),
            ("geo:31.2,121.4", BarcodePayloadKind::Geo),
            ("mailto:a@b.test", BarcodePayloadKind::Email),
            ("tel:+8613800000000", BarcodePayloadKind::Phone),
            ("smsto:10086:hi", BarcodePayloadKind::Sms),
            ("flag{a}", BarcodePayloadKind::Text),
            ("\u{1}\u{2}\u{3}\u{4}", BarcodePayloadKind::Binary),
            ("", BarcodePayloadKind::Text),
        ] {
            assert_eq!(classify_barcode_payload(text), kind, "{text:?}");
        }
    }
}
