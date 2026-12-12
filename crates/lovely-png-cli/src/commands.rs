use crate::load::{load, looks_like_png, Format, LoadedImage};
use crate::{write_file, Options};
use lovely_png_core::barcode::{
    repair_qr_finder_patterns, scan_barcodes_safe, supported_barcode_formats, BarcodeScanLevel,
};
use lovely_png_core::forensics::{
    extract_custom_lsb_native, inspect_trailing_data, render_bit_plane_native,
    run_deep_search_native, BitPlaneChannel, CustomLsbConfig, DeepSearchFinding, ZstegScanOrder,
};
use lovely_png_core::{
    analyze_authenticity_generic, analyze_authenticity_png, apply_dimension_candidate,
    auto_repair_png, decode_document, encode_rgba_to_png_bytes, recover_dimensions_by_crc,
    repair_raw_file_bytes, solve_dimensions_from_idat, validate_document, AuthenticityReport,
    FileContextHint, ImageSourceFormat, PngDocument, PreviewOptions,
};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

pub fn base_name(path: &str) -> &str {
    Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("image")
}

pub fn safe_name(name: &str) -> String {
    let clean: String = name
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    match clean.trim_matches('.') {
        "" => "file".into(),
        name => name.to_owned(),
    }
}

pub fn analyze(image: &LoadedImage, path: &str) -> AuthenticityReport {
    let context = FileContextHint {
        file_name: Some(base_name(path).into()),
        file_size: Some(image.raw.len() as u64),
        os_created_utc: None,
        os_modified_utc: None,
    };
    if let Some(doc) = &image.doc {
        return analyze_authenticity_png(doc, &image.raw, Some(&image.rgba), context, 90, 15.0);
    }
    let format = match image.format {
        Format::Png => ImageSourceFormat::Png,
        Format::Jpeg => ImageSourceFormat::Jpeg,
        Format::Webp => ImageSourceFormat::Webp,
        Format::Gif => ImageSourceFormat::Gif,
        Format::Bmp => ImageSourceFormat::Bmp,
        Format::Tiff => ImageSourceFormat::Tiff,
    };
    analyze_authenticity_generic(&image.raw, &image.rgba, format, context, 90, 15.0)
}

fn level(options: &Options) -> BarcodeScanLevel {
    if options.has("deep") {
        BarcodeScanLevel::Deep
    } else {
        BarcodeScanLevel::Quick
    }
}

pub fn decode(options: &Options) -> Result<Value, String> {
    let mut images = Vec::new();
    for path in options.images()? {
        let image = load(Path::new(path)).map_err(|e| format!("{path}: {e}"))?;
        let codes = scan_barcodes_safe(&image.rgba, image.native.as_ref(), level(options))?;
        images.push(json!({"file":path,"codes":codes}));
    }
    Ok(
        json!({"level": if options.has("deep") {"deep"} else {"quick"},"images":images,"readable_formats":supported_barcode_formats()}),
    )
}

pub fn scan(options: &Options) -> Result<Value, String> {
    let mut results = Vec::new();
    for (index, file) in options.images()?.iter().enumerate() {
        results.push(scan_one(file, options, index).map_err(|e| format!("{file}: {e}"))?);
    }
    Ok(if results.len() == 1 {
        results.remove(0)
    } else {
        json!({"images": results})
    })
}

fn scan_one(path: &str, options: &Options, index: usize) -> Result<Value, String> {
    let started = std::time::Instant::now();
    let zh = options.chinese();
    let image = load(Path::new(path))?;
    let deep = run_deep_search_native(
        image.doc.as_ref().unwrap_or(&PngDocument::new_empty()),
        Some(&image.rgba),
        image.native.as_ref(),
    );
    let scanned = match (image.doc.is_some(), zh) {
        (true, true) => deep.scanned_axes_zh.as_str(),
        (true, false) => deep.scanned_axes_en.as_str(),
        (false, true) => "仅扫描解码帧的像素位平面和像素缓冲区，不分析 PNG 数据块或 JPEG DCT 系数",
        (false, false) => {
            "Decoded frame bit planes and pixel buffer only; no PNG chunks or JPEG DCT coefficients"
        }
    };
    let findings: Vec<_> = deep.findings.iter().map(|f| json!({
        "id":f.id, "category": if zh {f.category.label_zh()} else {f.category.label_en()},
        "confidence":f.confidence,"headline":if zh {&f.headline_zh} else {&f.headline_en},
        "location":if zh {&f.where_zh} else {&f.where_en},"method":if zh {&f.method_zh} else {&f.method_en},
        "technical":f.tech_spec,"preview":f.preview_text,"copy_text":f.copy_text,
        "carved_file_type":f.carved_extension,"carved_bytes":f.carved_bytes.as_ref().map(Vec::len),
        "zip_entries":f.zip_entries.iter().map(|(name,_)| name).collect::<Vec<_>>(),"contains_image":f.openable_png_bytes.is_some()
    })).collect();
    let barcodes = scan_barcodes_safe(&image.rgba, image.native.as_ref(), level(options))?;
    // A QR can be drawn in a bit plane or encoded as a complete embedded image.
    // Keep the second case separate: its coordinates are not those of the input.
    let mut embedded_codes = Vec::new();
    if options.has("deep") {
        for (id, bytes) in deep
            .findings
            .iter()
            .filter_map(|f| {
                f.openable_png_bytes
                    .as_deref()
                    .or(f.carved_bytes.as_deref())
                    .map(|b| (f.id, b))
            })
            .filter(|(_, b)| b.len() <= 8 * 1024 * 1024 && image::guess_format(b).is_ok())
            .take(8)
        {
            let reader = image::ImageReader::new(std::io::Cursor::new(bytes));
            let Ok(reader) = reader.with_guessed_format() else {
                continue;
            };
            let Ok((w, h)) = reader.into_dimensions() else {
                continue;
            };
            if u64::from(w) * u64::from(h) > 4_000_000 {
                continue;
            }
            let Ok(decoded) = image::load_from_memory(bytes) else {
                continue;
            };
            let Ok(buf) =
                lovely_png_core::RgbaImageBuffer::from_raw(w, h, decoded.into_rgba8().into_raw())
            else {
                continue;
            };
            if let Ok(codes) = scan_barcodes_safe(&buf, None, BarcodeScanLevel::Quick) {
                if !codes.is_empty() {
                    embedded_codes.push(json!({"finding_id":id, "codes":codes}));
                }
            }
        }
    }
    let report = analyze(&image, path);
    let mut extracted = Vec::new();
    if let Some(dir) = options.get("extract") {
        let mut dir = PathBuf::from(dir);
        if options.positional().len() > 1 {
            dir.push(format!("{}_{}", index + 1, safe_name(base_name(path))));
        }
        for finding in &deep.findings {
            extract_finding(finding, &dir, &mut extracted)?;
        }
    }
    Ok(json!({
        "tool":"lovelypng-cli","version":crate::VERSION,"language":if zh {"zh"} else {"en"},
        "file":path,"format":image.format.name(),"file_size":image.raw.len(),"width":image.rgba.width,"height":image.rgba.height,
        "repaired_to_decode":image.repaired,"structure":image.doc.as_ref().map(|doc|structure_json(doc,zh)),
        "hidden_data":{"scanned":scanned,"finding_count":findings.len(),"findings":findings},
        "barcodes":barcodes,"embedded_barcodes":embedded_codes,"extracted_files":extracted,"elapsed_ms":started.elapsed().as_millis(),
        "authenticity":{
            "verdict_zh":report.verdict.label_zh(),"verdict_en":report.verdict.label_en(),"risk_score":report.overall_risk_score,
            "summary_zh":report.summary_zh,"summary_en":report.summary_en,"caveat_zh":report.caveat_zh,"caveat_en":report.caveat_en,
            "ai_verdict_zh":report.ai_report.verdict.label_zh(),"ai_verdict_en":report.ai_report.verdict.label_en(),
            "has_hard_evidence":report.ai_report.has_hard_evidence,"detected_tools":report.ai_report.detected_tools,
            "evidence":report.ai_report.evidence,"pillars":report.pillars,"tools":report.tool_fingerprints,
            "contradictions":report.contradictions,"timeline":report.timeline,
            "scores":{"ela":report.ela.anomaly_score,"copy_move":report.copy_move.anomaly_score,"block_grid":report.block_grid.anomaly_score}
        }
    }))
}

fn structure_json(doc: &PngDocument, zh: bool) -> Value {
    let chunks:Vec<_> = doc.chunks.iter().take(400).enumerate().map(|(i,c)|json!({
        "index":i,"type":String::from_utf8_lossy(&c.chunk_type.0),"length":c.data.len(),"offset":c.original_offset,"crc_ok":c.crc_valid
    })).collect();
    let issues:Vec<_> = validate_document(doc).into_iter().map(|i|json!({
        "code":i.code,"chunk_index":i.chunk_index,"severity":i.severity,"message":if zh {i.message_zh} else {i.message_en}
    })).collect();
    let ihdr = doc.parse_ihdr();
    json!({"width":ihdr.as_ref().map(|i|i.width),"height":ihdr.as_ref().map(|i|i.height),
        "bit_depth":ihdr.as_ref().map(|i|i.bit_depth),"color_type":ihdr.as_ref().map(|i|i.color_type),
        "interlaced":ihdr.is_some_and(|i|i.interlace!=0),"chunk_count":doc.chunks.len(),"chunks":chunks,"issues":issues,
        "signature_valid":doc.signature_valid,"trailing_data":inspect_trailing_data(doc)})
}

fn extract_finding(
    f: &DeepSearchFinding,
    dir: &Path,
    written: &mut Vec<PathBuf>,
) -> Result<(), String> {
    let prefix = format!("finding_{}", f.id);
    let mut save = |name: String, bytes: &[u8]| -> Result<(), String> {
        let path = dir.join(name);
        write_file(&path, bytes)?;
        written.push(path);
        Ok(())
    };
    if let Some(bytes) = &f.carved_bytes {
        let ext = safe_name(f.carved_extension.as_deref().unwrap_or("bin"));
        save(format!("{prefix}.{ext}"), bytes)?;
    }
    for (i, (name, bytes)) in f.zip_entries.iter().enumerate() {
        save(
            format!("{prefix}_{i}_{}", safe_name(base_name(name))),
            bytes,
        )?;
    }
    if let Some(png) = &f.openable_png_bytes {
        if Some(png) != f.carved_bytes.as_ref() {
            save(format!("{prefix}_image.png"), png)?;
        }
    }
    Ok(())
}

pub enum LsbOutput {
    Raw(Vec<u8>),
    Json(Value),
}

pub fn lsb(options: &Options) -> Result<LsbOutput, String> {
    let (path, spec) = match options.positional() {
        [path] => (path, "b1,rgb,lsb,xy"),
        [path, spec] => (path, spec.as_str()),
        _ => return Err("Expected lsb IMAGE [SPEC]".into()),
    };
    if options.has("out") && !options.has("raw") {
        return Err("lsb --out requires --raw".into());
    }
    if options.has("raw") && options.has("extract") {
        return Err("Choose either --raw or --extract".into());
    }
    let mut config = parse_lsb_spec(spec)?;
    config.max_bytes = options
        .get("max-bytes")
        .unwrap_or("4096")
        .parse::<usize>()
        .ok()
        .filter(|n| (1..=4194304).contains(n))
        .ok_or("--max-bytes must be 1..4194304")?;
    let image = load(Path::new(path))?;
    let data = extract_custom_lsb_native(&image.rgba, image.native.as_ref(), &config);
    if options.has("raw") {
        if let Some(out) = options.get("out") {
            write_file(out, &data.bytes)?;
            return Ok(LsbOutput::Json(
                json!({"file":path,"spec":spec,"bytes":data.bytes.len(),"out":out}),
            ));
        }
        return Ok(LsbOutput::Raw(data.bytes));
    }
    let mut files = Vec::new();
    if let Some(dir) = options.get("extract") {
        for (i, (name, bytes)) in data.zip_entries.iter().enumerate() {
            let file = Path::new(dir).join(format!("{i}_{}", safe_name(base_name(name))));
            write_file(&file, bytes)?;
            files.push(file);
        }
    }
    let printable = data
        .bytes
        .iter()
        .filter(|b| b.is_ascii_graphic() || b.is_ascii_whitespace())
        .count();
    Ok(LsbOutput::Json(
        json!({"file":path,"spec":spec,"bytes":data.bytes.len(),"hex":data.hex_preview,"ascii":data.ascii_preview,
        "text":String::from_utf8_lossy(&data.bytes),"detected_file_type":data.detected_magic,"extracted_files":files,
        "printable_ratio":printable as f64 / data.bytes.len().max(1) as f64,
        "zip_entries":data.zip_entries.iter().map(|(n,b)|json!({"name":n,"size":b.len()})).collect::<Vec<_>>() }),
    ))
}

fn parse_lsb_spec(spec: &str) -> Result<CustomLsbConfig, String> {
    let bad = || {
        format!("Invalid spec `{spec}`: expected b1..b8,channels[,lsb|msb[,xy|yx|xY|Yx|Xy|YX]]; b1 selects bit 0")
    };
    let parts: Vec<_> = spec.split(',').map(str::trim).collect();
    if !(2..=4).contains(&parts.len()) || !(1..=4).contains(&parts[1].len()) {
        return Err(bad());
    }
    let mask = match parts[0].as_bytes() {
        [b'b' | b'B', n @ b'1'..=b'8'] => u8::MAX >> (b'8' - n),
        b"all" => u8::MAX,
        _ => return Err(bad()),
    };
    let mut config = CustomLsbConfig {
        channel_masks: [0; 4],
        channel_count: parts[1].len(),
        ..Default::default()
    };
    for (slot, c) in parts[1].chars().enumerate() {
        let channel = "rgba".find(c.to_ascii_lowercase()).ok_or_else(bad)?;
        if config.channel_masks[channel] != 0 {
            return Err(bad());
        }
        config.channel_masks[channel] = mask;
        config.channel_order[slot] = channel;
    }
    config.msb_first = match parts.get(2).copied().unwrap_or("lsb") {
        "lsb" => false,
        "msb" => true,
        _ => return Err(bad()),
    };
    use ZstegScanOrder::*;
    config.scan_order = match parts.get(3).copied().unwrap_or("xy") {
        "xy" => Xy,
        "yx" => Yx,
        "xY" => XyBottomUp,
        "Yx" => YxBottomUp,
        "Xy" => XyRightToLeft,
        "YX" => YxRightToLeft,
        _ => return Err(bad()),
    };
    Ok(config)
}

pub fn planes(options: &Options) -> Result<Value, String> {
    let path = options.one_image("planes")?;
    let dir = Path::new(options.need("out")?);
    let image = load(Path::new(path))?;
    let depth = image.native.as_ref().map_or(8, |n| n.bit_depth);
    let mut files = Vec::new();
    let stem = safe_name(base_name(path));
    use BitPlaneChannel::*;
    for (label, channel) in [
        ("r", Red),
        ("g", Green),
        ("b", Blue),
        ("a", Alpha),
        ("rgb", CombinedRgb),
    ] {
        for bit in 0..depth {
            let plane = render_bit_plane_native(&image.rgba, image.native.as_ref(), channel, bit);
            let file = dir.join(format!("{stem}_{label}_bit{bit}.png"));
            write_file(
                &file,
                &encode_rgba_to_png_bytes(&plane).map_err(|e| e.to_string())?,
            )?;
            files.push(file);
        }
    }
    Ok(json!({"file": path, "bit_depth":depth, "files": files}))
}

// The normal loader may already have changed the damaged IHDR.
fn original_png(path: &str) -> Result<(Vec<u8>, PngDocument), String> {
    let raw = crate::load::read_input(Path::new(path))?;
    if !looks_like_png(&raw) {
        return Err(format!("Expected a PNG: {path}"));
    }
    let doc = PngDocument::from_bytes(&raw)
        .or_else(|_| repair_raw_file_bytes(&raw).map(|r| r.0))
        .map_err(|e| e.to_string())?;
    Ok((raw, doc))
}

pub fn height(options: &Options) -> Result<Value, String> {
    let path = options.one_image("height")?;
    let (_, doc) = original_png(path)?;
    let declared = doc.parse_ihdr().ok_or("Missing or invalid PNG IHDR")?;
    let mut candidates = solve_dimensions_from_idat(&doc, true, false);
    if let Some(crc) = recover_dimensions_by_crc(&doc) {
        candidates.retain(|c| {
            (c.width, c.height, c.color_type, c.bit_depth)
                != (crc.width, crc.height, crc.color_type, crc.bit_depth)
        });
        candidates.insert(0, crc);
    }
    if candidates.is_empty() {
        return Err("No PNG dimensions could be recovered".into());
    }
    let mut files = Vec::new();
    if let Some(dir) = options.get("out") {
        for (i, c) in candidates.iter().enumerate() {
            let candidate = apply_dimension_candidate(&doc, c).map_err(|e| e.to_string())?;
            let file = Path::new(dir).join(format!(
                "{}_{}_{}x{}.png",
                safe_name(base_name(path)),
                i + 1,
                c.width,
                c.height
            ));
            write_file(&file, &candidate.to_bytes())?;
            files.push(file);
        }
    }
    Ok(
        json!({"file":path, "width":declared.width,"height":declared.height,"candidates":candidates,"files":files}),
    )
}

pub fn repair(options: &Options) -> Result<Value, String> {
    let path = options.one_image("repair")?;
    let out = options.need("out")?;
    let (raw, doc) = original_png(path)?;
    let result = auto_repair_png(Some(&raw), &doc).map_err(|e| e.to_string())?;
    let decoded = decode_document(&result.repaired_doc, &PreviewOptions::default())
        .map_err(|e| format!("Repaired image is unreadable: {e}"))?;
    write_file(out, &result.repaired_doc.to_bytes())?;
    Ok(
        json!({"file":path,"out":out,"width":decoded.image.width,"height":decoded.image.height,
        "actions":result.actions,"remaining_errors":result.remaining_errors,"warnings":decoded.warnings}),
    )
}

pub fn qr_repair(options: &Options) -> Result<Value, String> {
    let path = options.one_image("qr-repair")?;
    let out = options.need("out")?;
    let image = load(Path::new(path))?;
    let result = repair_qr_finder_patterns(&image.rgba).ok_or("No QR finder repair candidate")?;
    write_file(
        out,
        &encode_rgba_to_png_bytes(&result.image).map_err(|e| e.to_string())?,
    )?;
    Ok(
        json!({"file":path,"out":out,"mode":result.mode,"module_px":result.module_px,"codes":result.decoded}),
    )
}
