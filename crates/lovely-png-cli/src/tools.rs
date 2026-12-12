//! Local image utilities. Output always goes through the CLI's exclusive file creator.

use base64::{engine::general_purpose::STANDARD, Engine};
use image::{
    codecs::{gif::GifDecoder, png::PngEncoder},
    imageops, AnimationDecoder, DynamicImage, ImageDecoder, ImageEncoder, ImageReader, Limits,
    Rgba, RgbaImage,
};
use serde_json::{json, Value};
use std::fs::File;
use std::io::{Cursor, Read, Write};
use std::path::Path;

const MAX_SIDE: u32 = 16_384;
const MAX_PIXELS: u64 = 16_777_216;
const MAX_FILE: u64 = 64 * 1024 * 1024;
const MAX_FRAMES: u64 = 1_000;
const MAX_FRAME_PIXELS: u64 = 100_000_000;

fn help() -> Value {
    json!({
        "usage": "lovelypng-cli tools OPERATION ARGS... --out PATH (new PNG unless otherwise noted)",
        "operations": [
            "invert|flip-h|flip-v IMAGE",
            "horizontal|vertical A B ... (2-256 images, transparent padding)",
            "grid COLUMNS A B ... (equal cells, top left aligned)",
            "xor|and|or|add|sub A B (same size; RGB, saturating arithmetic, keep A's alpha)",
            "stereo IMAGE SHIFT (XOR with pixels SHIFT places to the right; overlap only)",
            "arnold|arnold-inverse SQUARE_IMAGE [ITERATIONS] (default 1)",
            "gif-frames GIF (output directory: frame-0001.png, ...; completed frames remain on error)",
            "01 TEXT WIDTH HEIGHT (row-major, 0 black, 1 white)",
            "xy TEXT WIDTH HEIGHT (zero-based x,y black points on white, origin top left)",
            "rgb TEXT WIDTH HEIGHT (row-major decimal r,g,b in 0..255)",
            "rgb-export IMAGE (text, one r,g,b per line, alpha omitted)",
            "jpg-size|gif-size FILE WIDTH HEIGHT (patch JPEG SOF or GIF logical screen only; no resampling)",
            "base64-encode IMAGE (standard Base64 text of the original image file)",
            "base64-decode TEXT (image file; accepts standard Base64 or data:image/...;base64,... )"
        ],
        "text_separators": "commas or ASCII whitespace; 01 also accepts contiguous digits",
        "limits": {"max_side": MAX_SIDE, "pixels_per_image_or_layout": MAX_PIXELS,
            "image_bytes": MAX_FILE, "gif_frames": MAX_FRAMES, "gif_total_pixels": MAX_FRAME_PIXELS}
    })
}

pub fn run(options: &crate::Options) -> Result<Value, String> {
    let Some((op, args)) = options.positional().split_first() else {
        return Ok(help());
    };
    if op == "help" && args.is_empty() {
        return Ok(help());
    }
    let out = options
        .get("out")
        .ok_or("tools requires --out PATH; see tools help")?;
    let op = op.as_str();
    let image = match (op, args) {
        ("invert" | "flip-h" | "flip-v", [path]) => {
            let mut img = load(path)?;
            match op {
                "invert" => imageops::invert(&mut img),
                "flip-h" => imageops::flip_horizontal_in_place(&mut img),
                _ => imageops::flip_vertical_in_place(&mut img),
            }
            img
        }
        ("horizontal" | "vertical", paths) => layout(op, paths, 1)?,
        ("grid", [cols, paths @ ..]) => layout(op, paths, number(cols, "columns")?)?,
        ("xor" | "and" | "or" | "add" | "sub", [a, b]) => combine(op, load(a)?, &load(b)?)?,
        ("stereo", [path, shift]) => stereo(&load(path)?, number(shift, "shift")?)?,
        ("arnold" | "arnold-inverse", [path, rest @ ..]) if rest.len() <= 1 => {
            let count = rest.first().map_or(Ok(1), |s| number(s, "iterations"))?;
            arnold(&load(path)?, count, op == "arnold-inverse")?
        }
        ("gif-frames", [path]) => return gif_frames(path, out),
        ("01" | "xy" | "rgb" | "jpg-size" | "gif-size", [path, w, h]) => {
            let (w, h) = (number(w, "width")?, number(h, "height")?);
            check_size(w, h)?;
            if op.ends_with("-size") {
                return patch_size(op, path, out, w, h);
            }
            // Allow an entire rgb-export (at most 12 bytes per pixel) to round-trip.
            let bytes = read_file(path, 12 * MAX_PIXELS)?;
            let text = std::str::from_utf8(&bytes).map_err(|_| "Expected UTF-8 text")?;
            from_text(op, text, w, h)?
        }
        ("rgb-export", [path]) => {
            let img = load(path)?;
            let mut text = Vec::with_capacity(img.len() * 3);
            for &Rgba([r, g, b, _]) in img.pixels() {
                writeln!(text, "{r},{g},{b}").map_err(|e| e.to_string())?;
            }
            crate::write_file(out, &text)?;
            return Ok(result(op, out, &img));
        }
        ("base64-encode" | "base64-decode", [path]) => return base64_image(op, path, out),
        _ => {
            return Err(format!(
                "Unknown tool or invalid arguments for `{op}`; see tools help"
            ))
        }
    };
    write_png(Path::new(out), &image)?;
    Ok(result(op, out, &image))
}

fn result(op: &str, out: &str, img: &RgbaImage) -> Value {
    json!({"operation": op, "out": out, "width": img.width(), "height": img.height()})
}

fn number(s: &str, name: &str) -> Result<u32, String> {
    s.parse()
        .map_err(|_| format!("Expected a non-negative integer for {name}"))
}

fn check_size(w: u32, h: u32) -> Result<(), String> {
    if w == 0 || h == 0 || w > MAX_SIDE || h > MAX_SIDE || u64::from(w) * u64::from(h) > MAX_PIXELS
    {
        return Err(format!("Invalid dimensions {w}x{h}: each side must be 1..{MAX_SIDE}, at most {MAX_PIXELS} pixels"));
    }
    Ok(())
}

fn read_file(path: &str, limit: u64) -> Result<Vec<u8>, String> {
    let file = File::open(path).map_err(|e| format!("Cannot open {path}: {e}"))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("Cannot inspect {path}: {e}"))?;
    if !meta.is_file() || meta.len() > limit {
        return Err(format!(
            "Expected a regular file of at most {limit} bytes: {path}"
        ));
    }
    // Also enforce the bound if the input grows after the metadata check.
    let mut bytes = Vec::with_capacity(meta.len() as usize + 1);
    file.take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("Cannot read {path}: {e}"))?;
    if bytes.len() as u64 > limit {
        return Err(format!("Input exceeds {limit} bytes: {path}"));
    }
    Ok(bytes)
}

fn limits() -> Limits {
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_SIDE);
    limits.max_image_height = Some(MAX_SIDE);
    limits.max_alloc = Some(128 * 1024 * 1024);
    limits
}

fn decode(bytes: &[u8]) -> Result<RgbaImage, String> {
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    reader.limits(limits());
    let decoder = reader.into_decoder().map_err(|e| e.to_string())?;
    let (w, h) = decoder.dimensions();
    check_size(w, h)?;
    if decoder.total_bytes() > 128 * 1024 * 1024 {
        return Err("Decoded samples exceed 128 MiB".into());
    }
    DynamicImage::from_decoder(decoder)
        .map(DynamicImage::into_rgba8)
        .map_err(|e| e.to_string())
}

fn load(path: &str) -> Result<RgbaImage, String> {
    decode(&read_file(path, MAX_FILE)?).map_err(|e| format!("Cannot decode {path}: {e}"))
}

fn write_png(path: &Path, img: &RgbaImage) -> Result<(), String> {
    let mut bytes = Vec::new();
    PngEncoder::new(&mut bytes)
        .write_image(
            img,
            img.width(),
            img.height(),
            image::ExtendedColorType::Rgba8,
        )
        .map_err(|e| format!("Cannot encode PNG: {e}"))?;
    crate::write_file(path, &bytes)
}

fn layout(op: &str, paths: &[String], cols: u32) -> Result<RgbaImage, String> {
    if !(2..=256).contains(&paths.len()) || !(1..=paths.len() as u32).contains(&cols) {
        return Err("Layout needs 2..256 images and 1..image count columns".into());
    }
    let mut images = Vec::new();
    let (mut w, mut h) = (0, 0);
    let mut pixels = 0;
    for path in paths {
        let img = load(path)?;
        let (iw, ih) = img.dimensions();
        pixels += u64::from(iw) * u64::from(ih);
        if pixels > MAX_PIXELS {
            return Err(format!("Layout inputs exceed {MAX_PIXELS} pixels"));
        }
        w = if op == "horizontal" {
            w + iw
        } else {
            w.max(iw)
        };
        h = if op == "vertical" { h + ih } else { h.max(ih) };
        images.push(img);
    }
    let (cell_w, cell_h) = (w, h);
    if op == "grid" {
        w *= cols;
        h *= (images.len() as u32).div_ceil(cols);
    }
    check_size(w, h)?;
    let mut canvas = RgbaImage::new(w, h);
    let (mut x, mut y) = (0, 0);
    for (i, img) in images.iter().enumerate() {
        if op == "grid" {
            x = (i as u32 % cols) * cell_w;
            y = (i as u32 / cols) * cell_h;
        }
        imageops::replace(&mut canvas, img, x.into(), y.into());
        if op == "horizontal" {
            x += img.width();
        }
        if op == "vertical" {
            y += img.height();
        }
    }
    Ok(canvas)
}

fn combine(op: &str, mut a: RgbaImage, b: &RgbaImage) -> Result<RgbaImage, String> {
    if a.dimensions() != b.dimensions() {
        return Err(format!("{op} requires two images of identical dimensions"));
    }
    for (left, right) in a.pixels_mut().zip(b.pixels()) {
        for c in 0..3 {
            let (x, y) = (left[c], right[c]);
            left[c] = match op {
                "xor" => x ^ y,
                "and" => x & y,
                "or" => x | y,
                "add" => x.saturating_add(y),
                "sub" => x.saturating_sub(y),
                _ => unreachable!(),
            };
        }
    }
    Ok(a)
}

fn stereo(img: &RgbaImage, shift: u32) -> Result<RgbaImage, String> {
    if shift == 0 || shift >= img.width() {
        return Err("Shift must be positive and smaller than the image width".into());
    }
    Ok(RgbaImage::from_fn(
        img.width() - shift,
        img.height(),
        |x, y| {
            let mut p = img[(x, y)];
            let q = img[(x + shift, y)];
            for c in 0..3 {
                p[c] ^= q[c];
            }
            p
        },
    ))
}

fn arnold(img: &RgbaImage, mut iterations: u32, inverse: bool) -> Result<RgbaImage, String> {
    let n = img.width();
    if n != img.height() {
        return Err("Arnold transform requires a square image".into());
    }
    // Exponentiate the cat map modulo n once, rather than allocating an image per iteration.
    // Its determinant is 1, so the inverse works even for composite side lengths.
    let multiply = |[a, b, c, d]: [u32; 4], [e, f, g, h]: [u32; 4]| {
        [
            (a * e + b * g) % n,
            (a * f + b * h) % n,
            (c * e + d * g) % n,
            (c * f + d * h) % n,
        ]
    };
    let mut power = if inverse {
        [2, n - 1, n - 1, 1]
    } else {
        [1, 1, 1, 2]
    };
    let mut map = [1, 0, 0, 1];
    while iterations != 0 {
        if iterations & 1 != 0 {
            map = multiply(map, power);
        }
        power = multiply(power, power);
        iterations >>= 1;
    }
    let [a, b, c, d] = map;
    let mut dst = RgbaImage::new(n, n);
    for (x, y, &pixel) in img.enumerate_pixels() {
        dst[((a * x + b * y) % n, (c * x + d * y) % n)] = pixel;
    }
    Ok(dst)
}

fn gif_frames(path: &str, out: &str) -> Result<Value, String> {
    let bytes = read_file(path, MAX_FILE)?;
    let mut gif = GifDecoder::new(Cursor::new(bytes)).map_err(|e| format!("Invalid GIF: {e}"))?;
    gif.set_limits(limits()).map_err(|e| e.to_string())?;
    let (w, h) = gif.dimensions();
    check_size(w, h)?;
    let limit = MAX_FRAMES.min(MAX_FRAME_PIXELS / (u64::from(w) * u64::from(h)));
    let mut count = 0;
    for frame in gif.into_frames() {
        if count == limit {
            return Err(format!(
                "GIF frame limit reached; {count} frames already written to {out}"
            ));
        }
        let frame = frame.map_err(|e| format!("GIF frame {}: {e}", count + 1))?;
        let name = Path::new(out).join(format!("frame-{:04}.png", count + 1));
        write_png(&name, frame.buffer())?;
        count += 1;
    }
    if count == 0 {
        return Err("GIF contains no frames".into());
    }
    Ok(json!({"operation": "gif-frames", "out": out, "width": w, "height": h, "frames": count}))
}

fn from_text(op: &str, text: &str, w: u32, h: u32) -> Result<RgbaImage, String> {
    let text = text.trim_start_matches('\u{feff}');
    let separator = |c: char| c == ',' || c.is_ascii_whitespace();
    let mut img = RgbaImage::from_pixel(w, h, Rgba([255; 4]));
    let black = Rgba([0, 0, 0, 255]);
    if op == "01" {
        let mut bits = text.chars().filter(|&c| !separator(c));
        for pixel in img.pixels_mut() {
            match bits.next() {
                Some('0') => *pixel = black,
                Some('1') => (),
                _ => return Err("Expected one 0 or 1 per pixel".into()),
            }
        }
        if bits.next().is_some() {
            return Err("Extra data after the last bit".into());
        }
    } else {
        let mut fields = text.split(separator).filter(|s| !s.is_empty()).peekable();
        if op == "xy" {
            if fields.peek().is_none() {
                return Err("Expected x,y pairs".into());
            }
            while let Some(x) = fields.next() {
                let x = number(x, "x")?;
                let y = number(fields.next().ok_or("Missing y coordinate")?, "y")?;
                if x >= w || y >= h {
                    return Err(format!("Point ({x},{y}) is outside {w}x{h}"));
                }
                img[(x, y)] = black;
            }
        } else {
            for pixel in img.pixels_mut() {
                for channel in &mut pixel.0[..3] {
                    *channel = fields
                        .next()
                        .ok_or("Missing RGB samples")?
                        .parse()
                        .map_err(|_| "Expected RGB samples in 0..255")?;
                }
            }
            if fields.next().is_some() {
                return Err("Extra RGB samples".into());
            }
        }
    }
    Ok(img)
}

fn base64_image(op: &str, path: &str, out: &str) -> Result<Value, String> {
    let encode = op == "base64-encode";
    let bytes = if encode {
        read_file(path, MAX_FILE)?
    } else {
        let mut text = read_file(path, 96 * 1024 * 1024)?;
        text.retain(|c| !c.is_ascii_whitespace());
        let mut payload = text.as_slice();
        if text.starts_with(b"data:") {
            let comma = text
                .iter()
                .position(|&c| c == b',')
                .ok_or("Invalid data URI")?;
            if !text.starts_with(b"data:image/") || !text[..comma].ends_with(b";base64") {
                return Err("Expected an image Base64 data URI".into());
            }
            payload = &text[comma + 1..];
        }
        let decoded = STANDARD
            .decode(payload)
            .map_err(|e| format!("Invalid Base64: {e}"))?;
        if decoded.len() as u64 > MAX_FILE {
            return Err("Decoded image exceeds 64 MiB".into());
        }
        decoded
    };
    let info = result(op, out, &decode(&bytes)?);
    if encode {
        crate::write_file(out, STANDARD.encode(bytes).as_bytes())?;
    } else {
        crate::write_file(out, &bytes)?;
    }
    Ok(info)
}

fn patch_size(op: &str, path: &str, out: &str, w: u32, h: u32) -> Result<Value, String> {
    let mut bytes = read_file(path, MAX_FILE)?;
    // check_size bounds both dimensions well below u16::MAX. Do not decode a damaged source.
    let (w, h) = (w as u16, h as u16);
    if op == "gif-size" {
        if bytes.len() < 13 || !(bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a")) {
            return Err("Expected a GIF logical screen descriptor".into());
        }
        bytes[6..8].copy_from_slice(&w.to_le_bytes());
        bytes[8..10].copy_from_slice(&h.to_le_bytes());
    } else {
        let pos = jpeg_dimensions(&bytes).ok_or("Missing or malformed JPEG frame header")?;
        bytes[pos..pos + 2].copy_from_slice(&h.to_be_bytes());
        bytes[pos + 2..pos + 4].copy_from_slice(&w.to_be_bytes());
    }
    crate::write_file(out, &bytes)?;
    Ok(json!({"operation": op, "out": out, "width": w, "height": h, "header_only": true}))
}

/// Offset of height in the first SOF segment. Skip metadata by length, never scan entropy data.
fn jpeg_dimensions(bytes: &[u8]) -> Option<usize> {
    if !bytes.starts_with(&[0xff, 0xd8]) {
        return None;
    }
    let mut i = 2;
    while *bytes.get(i)? == 0xff {
        while *bytes.get(i)? == 0xff {
            i += 1;
        }
        let marker = bytes[i];
        i += 1;
        match marker {
            0x00 | 0xd8..=0xda => return None,
            0x01 | 0xd0..=0xd7 => continue,
            _ => (),
        }
        let len = u16::from_be_bytes([*bytes.get(i)?, *bytes.get(i + 1)?]) as usize;
        if len < 2 || len > bytes.len() - i {
            return None;
        }
        if matches!(marker, 0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf) {
            if len < 11 || len != 8 + 3 * bytes[i + 7] as usize {
                return None;
            }
            return Some(i + 3);
        }
        i += len;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs,
        path::PathBuf,
        sync::atomic::{AtomicUsize, Ordering},
    };

    struct Temp(PathBuf);
    impl Temp {
        fn new() -> Self {
            static ID: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "lovely-tools-{}-{}",
                std::process::id(),
                ID.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&dir).unwrap();
            Self(dir)
        }
        fn path(&self, name: &str) -> String {
            self.0.join(name).to_str().unwrap().to_owned()
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn tools(args: &[&str], out: &str) -> Result<Value, String> {
        let args: Vec<_> = args
            .iter()
            .chain([&"--out", &out])
            .map(|s| s.to_string())
            .collect();
        run(&crate::Options::parse("tools", &args)?)
    }

    fn sample() -> RgbaImage {
        RgbaImage::from_fn(3, 2, |x, y| Rgba([x as u8, y as u8, 10, 42]))
    }

    #[test]
    fn png_transforms_and_shift_preserve_alpha() {
        let tmp = Temp::new();
        let src = tmp.path("input.png");
        write_png(Path::new(&src), &sample()).unwrap();
        for (op, pixel) in [
            ("invert", [255, 255, 245, 42]),
            ("flip-h", [2, 0, 10, 42]),
            ("flip-v", [0, 1, 10, 42]),
        ] {
            let dst = tmp.path(op);
            tools(&[op, &src], &dst).unwrap();
            assert_eq!(load(&dst).unwrap()[(0, 0)].0, pixel);
        }
        let dst = tmp.path("shift.png");
        tools(&["stereo", &src, "1"], &dst).unwrap();
        let img = load(&dst).unwrap();
        assert_eq!(img.dimensions(), (2, 2));
        assert_eq!(img[(1, 1)].0, [3, 0, 0, 42]);
        assert!(stereo(&img, 0).is_err());
        assert!(stereo(&img, 2).is_err());
    }

    #[test]
    fn concurrent_writers_never_overwrite() {
        let tmp = Temp::new();
        let src = tmp.path("input.png");
        write_png(Path::new(&src), &sample()).unwrap();
        let out = tmp.path("nested/output.png");
        let gate = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            let tasks: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        gate.wait();
                        tools(&["invert", &src], &out)
                    })
                })
                .collect();
            assert_eq!(
                tasks
                    .into_iter()
                    .map(|t| t.join().unwrap())
                    .filter(Result::is_ok)
                    .count(),
                1
            );
        });
        assert!(tools(&["flip-v", &src], &out).is_err());
        assert_eq!(load(&out).unwrap()[(0, 0)].0, [255, 255, 245, 42]);
        assert!(tools(&["invert", &src], &src).is_err());
        assert_eq!(load(&src).unwrap(), sample());
    }

    #[test]
    fn layout_positions_and_padding() {
        let tmp = Temp::new();
        let a = tmp.path("a.png");
        let b = tmp.path("b.png");
        let dot = Rgba([2, 3, 4, 5]);
        write_png(Path::new(&a), &sample()).unwrap();
        write_png(Path::new(&b), &RgbaImage::from_pixel(1, 1, dot)).unwrap();
        for (op, size, pos) in [("horizontal", (4, 2), (3, 0)), ("vertical", (3, 3), (0, 2))] {
            let out = tmp.path(op);
            tools(&[op, &a, &b], &out).unwrap();
            let img = load(&out).unwrap();
            assert_eq!(img.dimensions(), size);
            assert_eq!(img[pos], dot);
            assert_eq!(img[(size.0 - 1, size.1 - 1)].0, [0; 4]);
        }
        let out = tmp.path("grid.png");
        tools(&["grid", "2", &a, &b, &b], &out).unwrap();
        let grid = load(&out).unwrap();
        assert_eq!(grid.dimensions(), (6, 4));
        assert_eq!(grid[(0, 2)], dot);
        assert_eq!(grid[(3, 0)], dot);
        assert_eq!(grid[(3, 2)].0, [0; 4]);
        assert!(tools(&["grid", "0", &a, &b], &tmp.path("bad")).is_err());
    }

    #[test]
    fn channel_operations_and_arnold_round_trip() {
        let a = RgbaImage::from_pixel(1, 1, Rgba([240, 2, 15, 7]));
        let b = RgbaImage::from_pixel(1, 1, Rgba([31, 5, 15, 255]));
        for (op, expected) in [
            ("xor", [239, 7, 0, 7]),
            ("and", [16, 0, 15, 7]),
            ("or", [255, 7, 15, 7]),
            ("add", [255, 7, 30, 7]),
            ("sub", [209, 0, 0, 7]),
        ] {
            assert_eq!(combine(op, a.clone(), &b).unwrap()[(0, 0)].0, expected);
        }
        assert!(combine("xor", a, &sample()).is_err());
        assert!(arnold(&sample(), 1, false).is_err());
        let img = RgbaImage::from_fn(6, 6, |x, y| Rgba([1, 2, x as u8, y as u8]));
        assert_eq!(arnold(&img, 1, false).unwrap()[(3, 5)], img[(1, 2)]);
        for count in [0, 1, 7, u32::MAX] {
            let shuffled = arnold(&img, count, false).unwrap();
            assert_eq!(arnold(&shuffled, count, true).unwrap(), img);
        }
    }

    #[test]
    fn text_imports_validate_shape_and_values() {
        let tmp = Temp::new();
        let src = tmp.path("rgb.txt");
        let dst = tmp.path("rgb.png");
        let exported = tmp.path("export.txt");
        fs::write(&src, "0,1,2\r\n253 254 255").unwrap();
        tools(&["rgb", &src, "2", "1"], &dst).unwrap();
        tools(&["rgb-export", &dst], &exported).unwrap();
        assert_eq!(
            fs::read_to_string(exported).unwrap(),
            "0,1,2\n253,254,255\n"
        );
        let bits = from_text("01", "01\n1,0", 2, 2).unwrap();
        assert_eq!(bits, from_text("xy", "0,0\n1,1", 2, 2).unwrap());
        assert_eq!(bits[(0, 0)].0, [0, 0, 0, 255]);
        for (op, text) in [
            ("01", "10"),
            ("01", "x"),
            ("xy", "2,0"),
            ("xy", "0"),
            ("rgb", "256,0,0"),
            ("rgb", "1,2"),
            ("rgb", "0,1,2,3"),
        ] {
            assert!(from_text(op, text, 1, 1).is_err());
        }
        for (w, h) in [(0, 1), (1, u32::MAX), (MAX_SIDE, MAX_SIDE)] {
            assert!(check_size(w, h).is_err());
        }
        assert!(read_file(&src, 1).is_err());
    }

    #[test]
    fn image_base64_preserves_exact_bytes_and_rejects_non_images() {
        let tmp = Temp::new();
        let src = tmp.path("in.png");
        let text = tmp.path("image.txt");
        let out = tmp.path("decoded.png");
        write_png(Path::new(&src), &sample()).unwrap();
        tools(&["base64-encode", &src], &text).unwrap();
        let encoded = fs::read_to_string(&text).unwrap();
        fs::write(&text, format!("data:image/png;base64,\r\n{encoded}\n")).unwrap();
        tools(&["base64-decode", &text], &out).unwrap();
        assert_eq!(fs::read(out).unwrap(), fs::read(src).unwrap());
        let bad = tmp.path("bad");
        fs::write(&text, "aGVsbG8=").unwrap();
        for op in ["base64-encode", "base64-decode"] {
            assert!(tools(&[op, &text], &bad).is_err());
        }
        assert!(!Path::new(&bad).exists());
    }

    #[test]
    fn gif_frames_and_logical_screen_patch() {
        let tmp = Temp::new();
        let src = tmp.path("in.gif");
        let out = tmp.path("frames");
        let mut bytes = Vec::new();
        {
            let mut encoder = image::codecs::gif::GifEncoder::new(&mut bytes);
            for c in [10, 20] {
                encoder
                    .encode_frame(image::Frame::new(RgbaImage::from_pixel(
                        2,
                        1,
                        Rgba([c, 0, 0, 255]),
                    )))
                    .unwrap();
            }
        }
        fs::write(&src, &bytes).unwrap();
        assert_eq!(tools(&["gif-frames", &src], &out).unwrap()["frames"], 2);
        assert_eq!(
            load(&tmp.path("frames/frame-0002.png")).unwrap()[(0, 0)][0],
            20
        );
        assert!(tools(&["gif-frames", &src], &out).is_err());
        let patched = tmp.path("out.gif");
        tools(&["gif-size", &src, "300", "2"], &patched).unwrap();
        bytes[6..10].copy_from_slice(&[44, 1, 2, 0]);
        assert_eq!(fs::read(patched).unwrap(), bytes);
    }

    #[test]
    fn jpeg_skips_embedded_markers_and_checks_lengths() {
        let tmp = Temp::new();
        let src = tmp.path("in.jpg");
        let out = tmp.path("out.jpg");
        // APP1 includes an unrelated SOF byte pair before a progressive, single-component SOF.
        let mut bytes = [
            255, 216, 255, 225, 0, 4, 255, 192, 255, 255, 194, 0, 11, 8, 0, 1, 0, 2, 1, 1, 17, 0,
            255, 217,
        ];
        for cut in 0..22 {
            assert!(jpeg_dimensions(&bytes[..cut]).is_none());
        }
        fs::write(&src, bytes).unwrap();
        assert!(tools(&["jpg-size", &src, "65536", "1"], &out).is_err());
        tools(&["jpg-size", &src, "258", "3"], &out).unwrap();
        bytes[14..18].copy_from_slice(&[0, 3, 1, 2]);
        assert_eq!(fs::read(out).unwrap(), bytes);
        bytes[3] = 0xda;
        assert!(jpeg_dimensions(&bytes).is_none());
    }
}
