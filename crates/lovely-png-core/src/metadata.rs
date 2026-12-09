use crate::optimize::{
    build_chunk, document_disk_bytes, refresh_chunk_crc, zlib_compress, zlib_decompress,
};
use crate::types::{ChunkId, ChunkType, CoreError, PngChunk, PngDocument};
use serde::{Deserialize, Serialize};

/// Parsed representation of a PNG `tEXt`, `zTXt`, or `iTXt` chunk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextEntry {
    pub chunk_id: ChunkId,
    pub chunk_type: ChunkType,
    pub keyword: String,
    pub text: String,
    pub compressed: bool,
    pub language_tag: Option<String>,
    pub translated_keyword: Option<String>,
}

/// Parsed UTC modification timestamp from a PNG `tIME` chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimeChunkInfo {
    pub chunk_id: ChunkId,
    pub year: u16,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
}

impl TimeChunkInfo {
    pub fn format_iso(&self) -> String {
        format!(
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02} UTC",
            self.year, self.month, self.day, self.hour, self.minute, self.second
        )
    }
}

/// A decoded EXIF/TIFF tag preview extracted from an `eXIf` chunk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExifTag {
    pub tag_id: u16,
    pub name: String,
    pub value: String,
}

/// Summary of an embedded `eXIf` chunk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExifSummary {
    pub chunk_id: ChunkId,
    pub byte_order: String,
    pub raw_len: usize,
    pub has_gps: bool,
    pub tags: Vec<ExifTag>,
}

/// Detected AI image generator ecosystem from embedded PNG text chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AiSource {
    StableDiffusionA1111,
    ComfyUi,
    NovelAi,
    GenericAi,
    Unknown,
}

impl AiSource {
    pub fn label(self) -> &'static str {
        match self {
            AiSource::StableDiffusionA1111 => "Stable Diffusion WebUI (A1111)",
            AiSource::ComfyUi => "ComfyUI",
            AiSource::NovelAi => "NovelAI",
            AiSource::GenericAi => "AI Generator",
            AiSource::Unknown => "Unknown",
        }
    }
}

/// Structured AI generation metadata extracted from PNG text chunks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AiGenerationInfo {
    pub source: AiSource,
    pub sources_detected: Vec<AiSource>,
    pub positive_prompt: Option<String>,
    pub negative_prompt: Option<String>,
    pub model: Option<String>,
    pub sampler: Option<String>,
    pub steps: Option<String>,
    pub cfg_scale: Option<String>,
    pub seed: Option<String>,
    pub size: Option<String>,
    pub software: Option<String>,
    pub raw_parameters: Option<String>,
    pub comfy_workflow_json: Option<String>,
    pub comfy_prompt_json: Option<String>,
    pub novelai_description: Option<String>,
    pub novelai_comment: Option<String>,
    pub extra_params: Vec<(String, String)>,
}

/// Privacy risk classification for an individual metadata finding or overall document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PrivacyRisk {
    Clean,
    Low,
    Medium,
    High,
}

impl PrivacyRisk {
    pub fn label_zh(self) -> &'static str {
        match self {
            PrivacyRisk::Clean => "纯净无隐私残留",
            PrivacyRisk::Low => "低风险",
            PrivacyRisk::Medium => "中风险",
            PrivacyRisk::High => "高风险",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            PrivacyRisk::Clean => "Clean",
            PrivacyRisk::Low => "Low Risk",
            PrivacyRisk::Medium => "Medium Risk",
            PrivacyRisk::High => "High Risk",
        }
    }
}

/// Individual privacy-relevant finding inside a PNG file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrivacyItem {
    pub chunk_id: Option<ChunkId>,
    pub chunk_type: Option<ChunkType>,
    pub category: String,
    pub risk: PrivacyRisk,
    pub byte_size: usize,
    pub is_ai_metadata: bool,
    pub summary_zh: String,
    pub summary_en: String,
}

/// Full privacy audit result produced by `scan_privacy_report`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrivacyReport {
    pub risk_level: PrivacyRisk,
    pub items: Vec<PrivacyItem>,
    pub removable_bytes: usize,
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Decodes text bytes preferring valid UTF-8 (commonly written by AI tools even into `tEXt`),
/// falling back to lossless ISO-8859-1 (Latin-1).
fn decode_latin1_or_utf8(bytes: &[u8]) -> String {
    if let Ok(s) = std::str::from_utf8(bytes) {
        s.to_owned()
    } else {
        bytes.iter().map(|&b| b as char).collect()
    }
}

/// Sanitizes a PNG text keyword (1..=79 printable Latin-1 chars, no NUL bytes).
fn sanitize_keyword(keyword: &str) -> Vec<u8> {
    let mut out: Vec<u8> = keyword
        .bytes()
        .filter(|&b| b != 0)
        .take(79)
        .collect();
    if out.is_empty() {
        out.extend_from_slice(b"Comment");
    }
    out
}

fn parse_text_chunk(chunk: &PngChunk) -> Option<TextEntry> {
    let data = &chunk.data;
    match chunk.chunk_type {
        ChunkType::TEXT => {
            let nul = data.iter().position(|&b| b == 0)?;
            let keyword = decode_latin1_or_utf8(&data[..nul]);
            let text = decode_latin1_or_utf8(&data[nul + 1..]);
            Some(TextEntry {
                chunk_id: chunk.id,
                chunk_type: ChunkType::TEXT,
                keyword,
                text,
                compressed: false,
                language_tag: None,
                translated_keyword: None,
            })
        }
        ChunkType::ZTXT => {
            let nul = data.iter().position(|&b| b == 0)?;
            if nul + 2 > data.len() {
                return None;
            }
            let keyword = decode_latin1_or_utf8(&data[..nul]);
            let _method = data[nul + 1];
            let compressed_bytes = &data[nul + 2..];
            let text = match zlib_decompress(compressed_bytes) {
                Ok(inflated) => decode_latin1_or_utf8(&inflated),
                Err(_) => String::from("<corrupt zTXt zlib payload>"),
            };
            Some(TextEntry {
                chunk_id: chunk.id,
                chunk_type: ChunkType::ZTXT,
                keyword,
                text,
                compressed: true,
                language_tag: None,
                translated_keyword: None,
            })
        }
        ChunkType::ITXT => {
            let kw_nul = data.iter().position(|&b| b == 0)?;
            if kw_nul + 3 > data.len() {
                return None;
            }
            let keyword = decode_latin1_or_utf8(&data[..kw_nul]);
            let comp_flag = data[kw_nul + 1];
            let _comp_method = data[kw_nul + 2];
            let rest = &data[kw_nul + 3..];

            let lang_nul = rest.iter().position(|&b| b == 0)?;
            let lang_str = String::from_utf8_lossy(&rest[..lang_nul]).into_owned();
            let rest = &rest[lang_nul + 1..];

            let trans_nul = rest.iter().position(|&b| b == 0)?;
            let trans_str = String::from_utf8_lossy(&rest[..trans_nul]).into_owned();
            let text_bytes = &rest[trans_nul + 1..];

            let compressed = comp_flag != 0;
            let text = if compressed {
                match zlib_decompress(text_bytes) {
                    Ok(inflated) => String::from_utf8_lossy(&inflated).into_owned(),
                    Err(_) => String::from("<corrupt iTXt zlib payload>"),
                }
            } else {
                String::from_utf8_lossy(text_bytes).into_owned()
            };

            Some(TextEntry {
                chunk_id: chunk.id,
                chunk_type: ChunkType::ITXT,
                keyword,
                text,
                compressed,
                language_tag: (!lang_str.is_empty()).then_some(lang_str),
                translated_keyword: (!trans_str.is_empty()).then_some(trans_str),
            })
        }
        _ => None,
    }
}

fn is_ai_text_entry(entry: &TextEntry) -> bool {
    let kw = entry.keyword.to_ascii_lowercase();
    if matches!(
        kw.as_str(),
        "parameters"
            | "workflow"
            | "prompt"
            | "sd-metadata"
            | "invokeai_metadata"
            | "dream"
            | "generation_data"
    ) {
        return true;
    }
    if kw == "software" {
        let val = entry.text.to_ascii_lowercase();
        if val.contains("novelai")
            || val.contains("comfyui")
            || val.contains("automatic1111")
            || val.contains("stable diffusion")
            || val.contains("invokeai")
            || val.contains("midjourney")
            || val.contains("forge")
        {
            return true;
        }
    }
    if matches!(kw.as_str(), "description" | "comment" | "title" | "source") {
        let trimmed = entry.text.trim();
        if trimmed.starts_with('{')
            && (trimmed.contains("\"prompt\"")
                || trimmed.contains("\"steps\"")
                || trimmed.contains("\"uc\"")
                || trimmed.contains("\"sampler\""))
        {
            return true;
        }
    }
    false
}

fn doc_has_novelai_software(entries: &[TextEntry]) -> bool {
    entries.iter().any(|e| {
        e.keyword.eq_ignore_ascii_case("Software")
            && e.text.to_ascii_lowercase().contains("novelai")
    })
}

fn is_ai_chunk_in_doc(entry: &TextEntry, all_entries: &[TextEntry]) -> bool {
    if is_ai_text_entry(entry) {
        return true;
    }
    if doc_has_novelai_software(all_entries) {
        let kw = entry.keyword.to_ascii_lowercase();
        if matches!(kw.as_str(), "description" | "comment" | "title" | "source") {
            return true;
        }
    }
    false
}

fn insert_before_iend(doc: &mut PngDocument, chunk: PngChunk) {
    if let Some(iend_idx) = doc
        .chunks
        .iter()
        .position(|c| c.chunk_type == ChunkType::IEND)
    {
        doc.chunks.insert(iend_idx, chunk);
    } else {
        doc.chunks.push(chunk);
    }
}

// ---------------------------------------------------------------------------
// Public text / time / EXIF parsing & building APIs
// ---------------------------------------------------------------------------

/// Extracts all `tEXt`, `zTXt`, and `iTXt` metadata entries in chunk order.
pub fn extract_text_entries(doc: &PngDocument) -> Vec<TextEntry> {
    doc.chunks
        .iter()
        .filter_map(parse_text_chunk)
        .collect()
}

/// Parses the `tIME` chunk if present and valid (7 bytes).
pub fn parse_time_chunk(doc: &PngDocument) -> Option<TimeChunkInfo> {
    let chunk = doc.first_chunk(ChunkType::TIME)?;
    if chunk.data.len() != 7 {
        return None;
    }
    let year = u16::from_be_bytes([chunk.data[0], chunk.data[1]]);
    Some(TimeChunkInfo {
        chunk_id: chunk.id,
        year,
        month: chunk.data[2],
        day: chunk.data[3],
        hour: chunk.data[4],
        minute: chunk.data[5],
        second: chunk.data[6],
    })
}

/// Builds a `tEXt` chunk with a fresh `ChunkId` and valid CRC.
pub fn make_text_chunk(doc: &mut PngDocument, keyword: &str, text: &str) -> PngChunk {
    let mut data = sanitize_keyword(keyword);
    data.push(0);
    data.extend_from_slice(text.as_bytes());
    build_chunk(doc, ChunkType::TEXT, data)
}

/// Builds a `zTXt` chunk with zlib-compressed payload and valid CRC.
pub fn make_ztxt_chunk(
    doc: &mut PngDocument,
    keyword: &str,
    text: &str,
) -> Result<PngChunk, CoreError> {
    let mut data = sanitize_keyword(keyword);
    data.push(0);
    data.push(0); // compression method 0 (zlib)
    let compressed = zlib_compress(text.as_bytes(), 6)?;
    data.extend_from_slice(&compressed);
    Ok(build_chunk(doc, ChunkType::ZTXT, data))
}

/// Builds an `iTXt` UTF-8 chunk (compressed or uncompressed) with valid CRC.
pub fn make_itxt_chunk(
    doc: &mut PngDocument,
    keyword: &str,
    text: &str,
    compressed: bool,
    language_tag: Option<&str>,
    translated_keyword: Option<&str>,
) -> Result<PngChunk, CoreError> {
    let mut data = sanitize_keyword(keyword);
    data.push(0);
    data.push(if compressed { 1 } else { 0 });
    data.push(0); // compression method 0 (zlib)
    if let Some(lang) = language_tag {
        data.extend(lang.bytes().filter(|&b| b != 0));
    }
    data.push(0);
    if let Some(trans) = translated_keyword {
        data.extend(trans.bytes().filter(|&b| b != 0));
    }
    data.push(0);

    if compressed {
        let comp = zlib_compress(text.as_bytes(), 6)?;
        data.extend_from_slice(&comp);
    } else {
        data.extend_from_slice(text.as_bytes());
    }
    Ok(build_chunk(doc, ChunkType::ITXT, data))
}

/// Builds a 7-byte `tIME` chunk with valid CRC.
pub fn make_time_chunk(
    doc: &mut PngDocument,
    year: u16,
    month: u8,
    day: u8,
    hour: u8,
    minute: u8,
    second: u8,
) -> PngChunk {
    let yb = year.to_be_bytes();
    let data = vec![
        yb[0],
        yb[1],
        month.clamp(1, 12),
        day.clamp(1, 31),
        hour.min(23),
        minute.min(59),
        second.min(60),
    ];
    build_chunk(doc, ChunkType::TIME, data)
}

/// Sets or replaces the document's `tIME` chunk and returns its `ChunkId`.
pub fn set_time_chunk(
    doc: &mut PngDocument,
    year: u16,
    month: u8,
    day: u8,
    hour: u8,
    minute: u8,
    second: u8,
) -> ChunkId {
    let yb = year.to_be_bytes();
    let data = vec![
        yb[0],
        yb[1],
        month.clamp(1, 12),
        day.clamp(1, 31),
        hour.min(23),
        minute.min(59),
        second.min(60),
    ];
    if let Some(chunk) = doc.chunks.iter_mut().find(|c| c.chunk_type == ChunkType::TIME) {
        chunk.data = data;
        refresh_chunk_crc(chunk);
        return chunk.id;
    }
    let chunk = build_chunk(doc, ChunkType::TIME, data);
    let id = chunk.id;
    insert_before_iend(doc, chunk);
    id
}

/// Updates an existing text chunk (`tEXt`, `zTXt`, or `iTXt`) in place by `ChunkId`,
/// preserving its chunk type, compression setting, and iTXt language metadata.
pub fn update_text_entry(
    doc: &mut PngDocument,
    chunk_id: ChunkId,
    keyword: &str,
    text: &str,
) -> Result<(), CoreError> {
    let existing_meta = {
        let chunk = doc
            .chunk_by_id(chunk_id)
            .ok_or(CoreError::ChunkNotFound(chunk_id))?;
        if !matches!(
            chunk.chunk_type,
            ChunkType::TEXT | ChunkType::ZTXT | ChunkType::ITXT
        ) {
            return Err(CoreError::InvalidChunkData(format!(
                "Chunk {} ({}) is not a text chunk",
                chunk_id, chunk.chunk_type
            )));
        }
        let parsed = parse_text_chunk(chunk);
        (
            chunk.chunk_type,
            parsed.as_ref().map(|p| p.compressed).unwrap_or(false),
            parsed.as_ref().and_then(|p| p.language_tag.clone()),
            parsed.as_ref().and_then(|p| p.translated_keyword.clone()),
        )
    };

    let (chunk_type, was_compressed, lang, trans) = existing_meta;
    let new_data = match chunk_type {
        ChunkType::TEXT => {
            let mut d = sanitize_keyword(keyword);
            d.push(0);
            d.extend_from_slice(text.as_bytes());
            d
        }
        ChunkType::ZTXT => {
            let mut d = sanitize_keyword(keyword);
            d.push(0);
            d.push(0);
            d.extend_from_slice(&zlib_compress(text.as_bytes(), 6)?);
            d
        }
        ChunkType::ITXT => {
            let mut d = sanitize_keyword(keyword);
            d.push(0);
            d.push(if was_compressed { 1 } else { 0 });
            d.push(0);
            if let Some(l) = lang {
                d.extend(l.bytes().filter(|&b| b != 0));
            }
            d.push(0);
            if let Some(t) = trans {
                d.extend(t.bytes().filter(|&b| b != 0));
            }
            d.push(0);
            if was_compressed {
                d.extend_from_slice(&zlib_compress(text.as_bytes(), 6)?);
            } else {
                d.extend_from_slice(text.as_bytes());
            }
            d
        }
        _ => unreachable!(),
    };

    let chunk = doc
        .chunk_by_id_mut(chunk_id)
        .ok_or(CoreError::ChunkNotFound(chunk_id))?;
    chunk.data = new_data;
    refresh_chunk_crc(chunk);
    Ok(())
}

/// Updates the first text chunk matching `keyword` (case-insensitive), or appends a new
/// `tEXt` (for pure ASCII) / `iTXt` (for UTF-8) chunk right before `IEND`.
pub fn upsert_text_entry(doc: &mut PngDocument, keyword: &str, text: &str) -> ChunkId {
    let existing_id = extract_text_entries(doc)
        .into_iter()
        .find(|e| e.keyword.eq_ignore_ascii_case(keyword))
        .map(|e| e.chunk_id);

    if let Some(id) = existing_id {
        if update_text_entry(doc, id, keyword, text).is_ok() {
            return id;
        }
    }

    let chunk = if text.is_ascii() && keyword.is_ascii() {
        make_text_chunk(doc, keyword, text)
    } else {
        make_itxt_chunk(doc, keyword, text, false, None, None)
            .unwrap_or_else(|_| make_text_chunk(doc, keyword, text))
    };
    let id = chunk.id;
    insert_before_iend(doc, chunk);
    id
}

// ---------------------------------------------------------------------------
// EXIF / TIFF lightweight parser
// ---------------------------------------------------------------------------

fn read_u16_endian(bytes: &[u8], off: usize, little_endian: bool) -> Option<u16> {
    let slice = bytes.get(off..off + 2)?;
    Some(if little_endian {
        u16::from_le_bytes([slice[0], slice[1]])
    } else {
        u16::from_be_bytes([slice[0], slice[1]])
    })
}

fn read_u32_endian(bytes: &[u8], off: usize, little_endian: bool) -> Option<u32> {
    let slice = bytes.get(off..off + 4)?;
    Some(if little_endian {
        u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]])
    } else {
        u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]])
    })
}

fn exif_tag_name(tag_id: u16) -> String {
    match tag_id {
        0x010E => "ImageDescription".to_string(),
        0x010F => "Make".to_string(),
        0x0110 => "Model".to_string(),
        0x0112 => "Orientation".to_string(),
        0x011A => "XResolution".to_string(),
        0x011B => "YResolution".to_string(),
        0x0131 => "Software".to_string(),
        0x0132 => "DateTime".to_string(),
        0x013B => "Artist".to_string(),
        0x8298 => "Copyright".to_string(),
        0x8769 => "ExifIFDPointer".to_string(),
        0x8825 => "GPSInfoIFDPointer".to_string(),
        0x9003 => "DateTimeOriginal".to_string(),
        0x9004 => "DateTimeDigitized".to_string(),
        0x9286 => "UserComment".to_string(),
        0xA431 => "BodySerialNumber".to_string(),
        0xA434 => "LensModel".to_string(),
        other => format!("Tag 0x{:04X}", other),
    }
}

fn parse_tiff_ifd(
    tiff: &[u8],
    ifd_offset: usize,
    little_endian: bool,
    tags_out: &mut Vec<ExifTag>,
    has_gps: &mut bool,
    depth: u8,
) {
    if depth > 2 || ifd_offset + 2 > tiff.len() {
        return;
    }
    let Some(entry_count) = read_u16_endian(tiff, ifd_offset, little_endian) else {
        return;
    };
    let count = (entry_count as usize).min(64);
    let mut sub_ifds: Vec<usize> = Vec::new();

    for i in 0..count {
        let entry_off = ifd_offset + 2 + i * 12;
        if entry_off + 12 > tiff.len() {
            break;
        }
        let Some(tag_id) = read_u16_endian(tiff, entry_off, little_endian) else {
            break;
        };
        let Some(field_type) = read_u16_endian(tiff, entry_off + 2, little_endian) else {
            break;
        };
        let Some(val_count) = read_u32_endian(tiff, entry_off + 4, little_endian) else {
            break;
        };
        let val_field_off = entry_off + 8;

        if tag_id == 0x8825 {
            *has_gps = true;
            tags_out.push(ExifTag {
                tag_id,
                name: "GPSInfo".to_string(),
                value: "GPS location block present".to_string(),
            });
            continue;
        }
        if tag_id == 0x8769 {
            if let Some(sub_off) = read_u32_endian(tiff, val_field_off, little_endian) {
                sub_ifds.push(sub_off as usize);
            }
            continue;
        }

        let value_str = match field_type {
            // ASCII string (type 2)
            2 => {
                let len = (val_count as usize).min(512);
                let slice_opt = if len <= 4 {
                    tiff.get(val_field_off..val_field_off + len)
                } else {
                    read_u32_endian(tiff, val_field_off, little_endian)
                        .and_then(|off| tiff.get(off as usize..(off as usize).saturating_add(len)))
                };
                slice_opt.map(|s| {
                    let trimmed = s.split(|&b| b == 0).next().unwrap_or(s);
                    String::from_utf8_lossy(trimmed).trim().to_owned()
                })
            }
            // SHORT (type 3)
            3 => read_u16_endian(tiff, val_field_off, little_endian).map(|v| v.to_string()),
            // LONG (type 4)
            4 => read_u32_endian(tiff, val_field_off, little_endian).map(|v| v.to_string()),
            // RATIONAL (type 5)
            5 => read_u32_endian(tiff, val_field_off, little_endian).and_then(|off| {
                let num = read_u32_endian(tiff, off as usize, little_endian)?;
                let den = read_u32_endian(tiff, off as usize + 4, little_endian)?;
                if den == 0 {
                    Some(format!("{num}/0"))
                } else if num % den == 0 {
                    Some(format!("{}", num / den))
                } else {
                    Some(format!("{num}/{den}"))
                }
            }),
            // UNDEFINED (type 7) - often UserComment
            7 => {
                let len = (val_count as usize).min(256);
                let slice_opt = if len <= 4 {
                    tiff.get(val_field_off..val_field_off + len)
                } else {
                    read_u32_endian(tiff, val_field_off, little_endian)
                        .and_then(|off| tiff.get(off as usize..(off as usize).saturating_add(len)))
                };
                slice_opt.and_then(|s| {
                    let body = if s.starts_with(b"ASCII\0\0\0") {
                        &s[8..]
                    } else {
                        s
                    };
                    let printable: String = body
                        .iter()
                        .copied()
                        .filter(|&b| (0x20..=0x7E).contains(&b))
                        .map(|b| b as char)
                        .collect();
                    let trimmed = printable.trim().to_owned();
                    (!trimmed.is_empty()).then_some(trimmed)
                })
            }
            _ => None,
        };

        if let Some(val) = value_str {
            if !val.is_empty() {
                tags_out.push(ExifTag {
                    tag_id,
                    name: exif_tag_name(tag_id),
                    value: val,
                });
            }
        }
    }

    for sub_off in sub_ifds {
        parse_tiff_ifd(tiff, sub_off, little_endian, tags_out, has_gps, depth + 1);
    }
}

/// Parses an `eXIf` chunk (TIFF header + IFD0/ExifIFD tags + ASCII fallback preview).
pub fn parse_exif_info(doc: &PngDocument) -> Option<ExifSummary> {
    let chunk = doc.first_chunk(ChunkType::EXIF)?;
    let raw = &chunk.data;
    let tiff = if raw.starts_with(b"Exif\0\0") {
        &raw[6..]
    } else {
        raw.as_slice()
    };

    let mut tags = Vec::new();
    let mut has_gps = false;
    let mut byte_order = "Unknown".to_string();

    if tiff.len() >= 8 {
        let endian = match &tiff[0..2] {
            b"II" => {
                byte_order = "Little-Endian (II)".to_string();
                Some(true)
            }
            b"MM" => {
                byte_order = "Big-Endian (MM)".to_string();
                Some(false)
            }
            _ => None,
        };

        if let Some(little_endian) = endian {
            if read_u16_endian(tiff, 2, little_endian) == Some(42) {
                if let Some(ifd0) = read_u32_endian(tiff, 4, little_endian) {
                    parse_tiff_ifd(tiff, ifd0 as usize, little_endian, &mut tags, &mut has_gps, 0);
                }
            }
        }
    }

    // Fallback ASCII preview if non-standard EXIF yielded no parsed IFD tags
    if tags.is_empty() && !raw.is_empty() {
        let mut current = String::new();
        let mut idx = 0u16;
        for &b in raw {
            if (0x20..=0x7E).contains(&b) {
                current.push(b as char);
            } else {
                if current.len() >= 4 {
                    tags.push(ExifTag {
                        tag_id: idx,
                        name: "ASCII".to_string(),
                        value: current.clone(),
                    });
                    idx = idx.saturating_add(1);
                    if tags.len() >= 8 {
                        break;
                    }
                }
                current.clear();
            }
        }
        if current.len() >= 4 && tags.len() < 8 {
            tags.push(ExifTag {
                tag_id: idx,
                name: "ASCII".to_string(),
                value: current,
            });
        }
    }

    Some(ExifSummary {
        chunk_id: chunk.id,
        byte_order,
        raw_len: raw.len(),
        has_gps,
        tags,
    })
}

// ---------------------------------------------------------------------------
// AI PNG Info Workshop (A1111, ComfyUI, NovelAI)
// ---------------------------------------------------------------------------

/// Splits a comma-separated A1111 metadata line while respecting quotes and `{}`/`[]` nesting.
fn split_a1111_params(line: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut depth_brace = 0i32;
    let mut depth_bracket = 0i32;
    let mut in_quotes = false;
    let mut prev_escape = false;

    for (idx, ch) in line.char_indices() {
        if in_quotes {
            if prev_escape {
                prev_escape = false;
            } else if ch == '\\' {
                prev_escape = true;
            } else if ch == '"' {
                in_quotes = false;
            }
            continue;
        }
        match ch {
            '"' => in_quotes = true,
            '{' => depth_brace += 1,
            '}' => depth_brace = (depth_brace - 1).max(0),
            '[' => depth_bracket += 1,
            ']' => depth_bracket = (depth_bracket - 1).max(0),
            ',' if depth_brace == 0 && depth_bracket == 0 => {
                let seg = line[start..idx].trim();
                if !seg.is_empty() {
                    parts.push(seg);
                }
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = line[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

struct ParsedA1111 {
    positive: String,
    negative: Option<String>,
    params_line: Option<String>,
    kv_pairs: Vec<(String, String)>,
}

fn parse_a1111_parameters(raw: &str) -> ParsedA1111 {
    let normalized = raw.replace("\r\n", "\n");
    let lines: Vec<&str> = normalized.lines().collect();

    // Locate the trailing metadata line (typically starts with "Steps:")
    let params_line_idx = lines.iter().rposition(|line| {
        let t = line.trim_start();
        t.starts_with("Steps:")
            || (t.contains("Sampler:") && t.contains("CFG scale:"))
            || (t.contains("Steps:") && t.contains("Seed:"))
    });

    let (body_lines, params_line) = match params_line_idx {
        Some(idx) => (&lines[..idx], Some(lines[idx..].join("\n"))),
        None => (lines.as_slice(), None),
    };

    let body = body_lines.join("\n");
    let (positive, negative) = if let Some(neg_pos) = body.find("Negative prompt:") {
        let pos = body[..neg_pos].trim().to_owned();
        let neg = body[neg_pos + "Negative prompt:".len()..].trim().to_owned();
        (pos, Some(neg))
    } else {
        (body.trim().to_owned(), None)
    };

    let mut kv_pairs = Vec::new();
    if let Some(ref pline) = params_line {
        for item in split_a1111_params(pline) {
            if let Some((k, v)) = item.split_once(':') {
                let k = k.trim();
                let v = v.trim();
                if !k.is_empty() {
                    kv_pairs.push((k.to_owned(), v.to_owned()));
                }
            }
        }
    }

    ParsedA1111 {
        positive,
        negative,
        params_line,
        kv_pairs,
    }
}

fn extract_comfy_prompt_fields(val: &serde_json::Value, info: &mut AiGenerationInfo) {
    let Some(map) = val.as_object() else {
        return;
    };

    let mut pos_node_id: Option<String> = None;
    let mut neg_node_id: Option<String> = None;

    for node in map.values() {
        let class_type = node
            .get("class_type")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let Some(inputs) = node.get("inputs").and_then(|v| v.as_object()) else {
            continue;
        };

        if class_type.contains("Sampler") {
            if info.steps.is_none() {
                if let Some(v) = inputs.get("steps") {
                    info.steps = Some(v.to_string().trim_matches('"').to_owned());
                }
            }
            if info.cfg_scale.is_none() {
                if let Some(v) = inputs.get("cfg") {
                    info.cfg_scale = Some(v.to_string().trim_matches('"').to_owned());
                }
            }
            if info.seed.is_none() {
                if let Some(v) = inputs.get("seed").or_else(|| inputs.get("noise_seed")) {
                    info.seed = Some(v.to_string().trim_matches('"').to_owned());
                }
            }
            if info.sampler.is_none() {
                if let Some(v) = inputs.get("sampler_name").and_then(|v| v.as_str()) {
                    info.sampler = Some(v.to_owned());
                }
            }
            if let Some(arr) = inputs.get("positive").and_then(|v| v.as_array()) {
                if let Some(id) = arr.first().and_then(|v| v.as_str()) {
                    pos_node_id = Some(id.to_owned());
                }
            }
            if let Some(arr) = inputs.get("negative").and_then(|v| v.as_array()) {
                if let Some(id) = arr.first().and_then(|v| v.as_str()) {
                    neg_node_id = Some(id.to_owned());
                }
            }
        }

        if (class_type.contains("CheckpointLoader") || class_type.contains("UNETLoader"))
            && info.model.is_none()
        {
            if let Some(m) = inputs
                .get("ckpt_name")
                .or_else(|| inputs.get("unet_name"))
                .and_then(|v| v.as_str())
            {
                info.model = Some(m.to_owned());
            }
        }
    }

    if let Some(ref pid) = pos_node_id {
        if info.positive_prompt.is_none() {
            if let Some(text) = map
                .get(pid)
                .and_then(|n| n.get("inputs"))
                .and_then(|i| i.get("text"))
                .and_then(|t| t.as_str())
            {
                if !text.trim().is_empty() {
                    info.positive_prompt = Some(text.trim().to_owned());
                }
            }
        }
    }
    if let Some(ref nid) = neg_node_id {
        if info.negative_prompt.is_none() {
            if let Some(text) = map
                .get(nid)
                .and_then(|n| n.get("inputs"))
                .and_then(|i| i.get("text"))
                .and_then(|t| t.as_str())
            {
                if !text.trim().is_empty() {
                    info.negative_prompt = Some(text.trim().to_owned());
                }
            }
        }
    }

    // Fallback: scan CLIPTextEncode nodes if prompts were not linked through KSampler
    if info.positive_prompt.is_none() {
        for node in map.values() {
            let ct = node.get("class_type").and_then(|v| v.as_str()).unwrap_or("");
            if ct.contains("CLIPTextEncode") {
                if let Some(text) = node
                    .get("inputs")
                    .and_then(|i| i.get("text"))
                    .and_then(|t| t.as_str())
                {
                    if !text.trim().is_empty() {
                        info.positive_prompt = Some(text.trim().to_owned());
                        break;
                    }
                }
            }
        }
    }
}

/// Extracts structured AI generation parameters from Stable Diffusion WebUI (A1111),
/// ComfyUI (`workflow`/`prompt` JSON), NovelAI (`Software`/`Description`/`Comment`),
/// and generic AI metadata chunks.
pub fn extract_ai_info(doc: &PngDocument) -> Option<AiGenerationInfo> {
    let entries = extract_text_entries(doc);
    if entries.is_empty() {
        return None;
    }

    let mut info = AiGenerationInfo {
        source: AiSource::Unknown,
        sources_detected: Vec::new(),
        positive_prompt: None,
        negative_prompt: None,
        model: None,
        sampler: None,
        steps: None,
        cfg_scale: None,
        seed: None,
        size: None,
        software: None,
        raw_parameters: None,
        comfy_workflow_json: None,
        comfy_prompt_json: None,
        novelai_description: None,
        novelai_comment: None,
        extra_params: Vec::new(),
    };

    let push_source = |sources: &mut Vec<AiSource>, src: AiSource| {
        if !sources.contains(&src) {
            sources.push(src);
        }
    };

    // 1. Stable Diffusion WebUI (A1111) "parameters"
    if let Some(param_entry) = entries
        .iter()
        .find(|e| e.keyword.eq_ignore_ascii_case("parameters"))
    {
        push_source(&mut info.sources_detected, AiSource::StableDiffusionA1111);
        info.raw_parameters = Some(param_entry.text.clone());
        let parsed = parse_a1111_parameters(&param_entry.text);
        if !parsed.positive.is_empty() {
            info.positive_prompt = Some(parsed.positive);
        }
        if let Some(neg) = parsed.negative {
            if !neg.is_empty() {
                info.negative_prompt = Some(neg);
            }
        }
        for (k, v) in parsed.kv_pairs {
            match k.to_ascii_lowercase().as_str() {
                "steps" => info.steps = Some(v),
                "sampler" => info.sampler = Some(v),
                "cfg scale" => info.cfg_scale = Some(v),
                "seed" => info.seed = Some(v),
                "size" => info.size = Some(v),
                "model" => info.model = Some(v),
                "model hash" if info.model.is_none() => info.model = Some(format!("hash:{v}")),
                _ => info.extra_params.push((k, v)),
            }
        }
    }

    // 2. ComfyUI "workflow" & "prompt" JSON
    for entry in &entries {
        if entry.keyword.eq_ignore_ascii_case("workflow") {
            let trimmed = entry.text.trim();
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
                push_source(&mut info.sources_detected, AiSource::ComfyUi);
                info.comfy_workflow_json =
                    serde_json::to_string_pretty(&val).ok().or_else(|| Some(entry.text.clone()));
            }
        } else if entry.keyword.eq_ignore_ascii_case("prompt") {
            let trimmed = entry.text.trim();
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
                push_source(&mut info.sources_detected, AiSource::ComfyUi);
                extract_comfy_prompt_fields(&val, &mut info);
                info.comfy_prompt_json =
                    serde_json::to_string_pretty(&val).ok().or_else(|| Some(entry.text.clone()));
            } else if !trimmed.is_empty() {
                push_source(&mut info.sources_detected, AiSource::GenericAi);
                if info.positive_prompt.is_none() {
                    info.positive_prompt = Some(trimmed.to_owned());
                }
            }
        }
    }

    // 3. NovelAI ("Software": "NovelAI", "Description", "Comment")
    let has_novelai_sw = doc_has_novelai_software(&entries);
    if let Some(sw) = entries
        .iter()
        .find(|e| e.keyword.eq_ignore_ascii_case("Software"))
    {
        let sw_low = sw.text.to_ascii_lowercase();
        if has_novelai_sw {
            push_source(&mut info.sources_detected, AiSource::NovelAi);
            info.software = Some(sw.text.clone());
        } else if sw_low.contains("comfyui") {
            push_source(&mut info.sources_detected, AiSource::ComfyUi);
            info.software = Some(sw.text.clone());
        } else if sw_low.contains("automatic1111")
            || sw_low.contains("stable diffusion")
            || sw_low.contains("invokeai")
            || sw_low.contains("midjourney")
            || sw_low.contains("flux")
        {
            push_source(&mut info.sources_detected, AiSource::GenericAi);
            info.software = Some(sw.text.clone());
        }
    }

    if has_novelai_sw {
        if let Some(desc) = entries
            .iter()
            .find(|e| e.keyword.eq_ignore_ascii_case("Description"))
        {
            info.novelai_description = Some(desc.text.clone());
            if info.positive_prompt.is_none() && !desc.text.trim().is_empty() {
                info.positive_prompt = Some(desc.text.trim().to_owned());
            }
        }
    }

    if let Some(comment) = entries
        .iter()
        .find(|e| e.keyword.eq_ignore_ascii_case("Comment"))
    {
        let trimmed = comment.text.trim();
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
            let looks_nai = has_novelai_sw
                || val.get("uc").is_some()
                || (val.get("steps").is_some() && val.get("sampler").is_some());
            if looks_nai {
                push_source(&mut info.sources_detected, AiSource::NovelAi);
                info.novelai_comment =
                    serde_json::to_string_pretty(&val).ok().or_else(|| Some(comment.text.clone()));
                if info.positive_prompt.is_none() {
                    if let Some(p) = val.get("prompt").and_then(|v| v.as_str()) {
                        info.positive_prompt = Some(p.to_owned());
                    }
                }
                if info.negative_prompt.is_none() {
                    if let Some(uc) = val.get("uc").and_then(|v| v.as_str()) {
                        info.negative_prompt = Some(uc.to_owned());
                    }
                }
                if info.steps.is_none() {
                    if let Some(v) = val.get("steps") {
                        info.steps = Some(v.to_string().trim_matches('"').to_owned());
                    }
                }
                if info.sampler.is_none() {
                    if let Some(v) = val.get("sampler").and_then(|v| v.as_str()) {
                        info.sampler = Some(v.to_owned());
                    }
                }
                if info.cfg_scale.is_none() {
                    if let Some(v) = val.get("scale") {
                        info.cfg_scale = Some(v.to_string().trim_matches('"').to_owned());
                    }
                }
                if info.seed.is_none() {
                    if let Some(v) = val.get("seed") {
                        info.seed = Some(v.to_string().trim_matches('"').to_owned());
                    }
                }
            }
        } else if has_novelai_sw && !trimmed.is_empty() {
            info.novelai_comment = Some(comment.text.clone());
        }
    }

    // 4. Generic AI keys (InvokeAI / Dream / sd-metadata)
    for entry in &entries {
        let kw = entry.keyword.to_ascii_lowercase();
        if matches!(kw.as_str(), "sd-metadata" | "invokeai_metadata" | "dream") {
            push_source(&mut info.sources_detected, AiSource::GenericAi);
            if info.positive_prompt.is_none() && !entry.text.trim().is_empty() {
                info.positive_prompt = Some(entry.text.trim().to_owned());
            }
        }
    }

    if info.sources_detected.is_empty() {
        return None;
    }

    info.source = if info
        .sources_detected
        .contains(&AiSource::StableDiffusionA1111)
    {
        AiSource::StableDiffusionA1111
    } else if info.sources_detected.contains(&AiSource::ComfyUi) {
        AiSource::ComfyUi
    } else if info.sources_detected.contains(&AiSource::NovelAi) {
        AiSource::NovelAi
    } else {
        info.sources_detected[0]
    };

    Some(info)
}

/// Updates (or creates) the Stable Diffusion WebUI `parameters` chunk with new positive
/// and negative prompts while preserving existing generation settings (`Steps`, `Sampler`, etc.).
pub fn update_sd_prompt(doc: &mut PngDocument, positive: &str, negative: &str) -> ChunkId {
    let existing_params_line = extract_text_entries(doc)
        .into_iter()
        .find(|e| e.keyword.eq_ignore_ascii_case("parameters"))
        .and_then(|e| parse_a1111_parameters(&e.text).params_line);

    let mut rebuilt = positive.trim().to_owned();
    let neg_trimmed = negative.trim();
    if !neg_trimmed.is_empty() {
        if !rebuilt.is_empty() {
            rebuilt.push('\n');
        }
        rebuilt.push_str("Negative prompt: ");
        rebuilt.push_str(neg_trimmed);
    }
    if let Some(params_line) = existing_params_line {
        let trimmed = params_line.trim();
        if !trimmed.is_empty() {
            if !rebuilt.is_empty() {
                rebuilt.push('\n');
            }
            rebuilt.push_str(trimmed);
        }
    }

    upsert_text_entry(doc, "parameters", &rebuilt)
}

// ---------------------------------------------------------------------------
// Privacy Scrubber
// ---------------------------------------------------------------------------

/// Scans the document for privacy-sensitive metadata (`eXIf`, `tEXt`, `zTXt`, `iTXt`,
/// `tIME`, and trailing data after `IEND`).
pub fn scan_privacy_report(doc: &PngDocument) -> PrivacyReport {
    scan_privacy_report_with_options(doc, false)
}

/// Same as `scan_privacy_report`, with optional `pHYs` DPI chunk auditing.
pub fn scan_privacy_report_with_options(doc: &PngDocument, include_phys: bool) -> PrivacyReport {
    let entries = extract_text_entries(doc);
    let mut items = Vec::new();
    let mut removable_bytes = 0usize;

    for chunk in &doc.chunks {
        let disk_len = chunk.total_disk_len();
        match chunk.chunk_type {
            ChunkType::EXIF => {
                let exif_summary = parse_exif_info(doc);
                let has_gps = exif_summary.as_ref().map(|e| e.has_gps).unwrap_or(false);
                let tag_count = exif_summary.as_ref().map(|e| e.tags.len()).unwrap_or(0);
                let (zh, en) = if has_gps {
                    (
                        format!("发现 EXIF 元数据（含 GPS 位置信息，{tag_count} 项标签）"),
                        format!("EXIF metadata found (includes GPS location, {tag_count} tags)"),
                    )
                } else {
                    (
                        format!("发现 EXIF 拍摄/软件元数据（{tag_count} 项标签，{disk_len} 字节）"),
                        format!("EXIF camera/software metadata ({tag_count} tags, {disk_len} bytes)"),
                    )
                };
                items.push(PrivacyItem {
                    chunk_id: Some(chunk.id),
                    chunk_type: Some(ChunkType::EXIF),
                    category: "EXIF".to_string(),
                    risk: PrivacyRisk::High,
                    byte_size: disk_len,
                    is_ai_metadata: false,
                    summary_zh: zh,
                    summary_en: en,
                });
                removable_bytes += disk_len;
            }
            ChunkType::TEXT | ChunkType::ZTXT | ChunkType::ITXT => {
                let parsed = entries.iter().find(|e| e.chunk_id == chunk.id);
                let kw = parsed.map(|p| p.keyword.as_str()).unwrap_or("Text");
                let txt = parsed.map(|p| p.text.as_str()).unwrap_or("");
                let is_ai = parsed
                    .map(|p| is_ai_chunk_in_doc(p, &entries))
                    .unwrap_or(false);

                let kw_low = kw.to_ascii_lowercase();
                let contains_path_or_email = txt.contains("C:\\")
                    || txt.contains("/Users/")
                    || txt.contains("/home/")
                    || txt.contains('@');

                let (category, risk) = if is_ai {
                    ("AI Prompt".to_string(), PrivacyRisk::Medium)
                } else if contains_path_or_email || kw_low.contains("xmp") {
                    ("Sensitive Text".to_string(), PrivacyRisk::High)
                } else if matches!(
                    kw_low.as_str(),
                    "author" | "artist" | "creator" | "software" | "source" | "copyright" | "owner"
                ) {
                    ("Author/Software".to_string(), PrivacyRisk::Medium)
                } else {
                    ("Text".to_string(), PrivacyRisk::Low)
                };

                let preview: String = txt.chars().take(48).collect();
                items.push(PrivacyItem {
                    chunk_id: Some(chunk.id),
                    chunk_type: Some(chunk.chunk_type),
                    category,
                    risk,
                    byte_size: disk_len,
                    is_ai_metadata: is_ai,
                    summary_zh: format!("{} 文本块 `{kw}`：\"{preview}\"", chunk.chunk_type),
                    summary_en: format!("{} text chunk `{kw}`: \"{preview}\"", chunk.chunk_type),
                });
                removable_bytes += disk_len;
            }
            ChunkType::TIME => {
                let ts = parse_time_chunk(doc)
                    .map(|t| t.format_iso())
                    .unwrap_or_else(|| "invalid timestamp".to_string());
                items.push(PrivacyItem {
                    chunk_id: Some(chunk.id),
                    chunk_type: Some(ChunkType::TIME),
                    category: "Timestamp".to_string(),
                    risk: PrivacyRisk::Medium,
                    byte_size: disk_len,
                    is_ai_metadata: false,
                    summary_zh: format!("包含最后修改时间 tIME：{ts}"),
                    summary_en: format!("Contains modification timestamp tIME: {ts}"),
                });
                removable_bytes += disk_len;
            }
            ChunkType::PHYS if include_phys => {
                items.push(PrivacyItem {
                    chunk_id: Some(chunk.id),
                    chunk_type: Some(ChunkType::PHYS),
                    category: "Physical DPI".to_string(),
                    risk: PrivacyRisk::Low,
                    byte_size: disk_len,
                    is_ai_metadata: false,
                    summary_zh: "包含物理分辨率 pHYs（可能反映输出设备 DPI）".to_string(),
                    summary_en: "Contains physical resolution pHYs (DPI/scaling hint)".to_string(),
                });
            }
            _ => {}
        }
    }

    if !doc.trailing_data.is_empty() {
        let len = doc.trailing_data.len();
        items.push(PrivacyItem {
            chunk_id: None,
            chunk_type: None,
            category: "Trailing Data".to_string(),
            risk: PrivacyRisk::High,
            byte_size: len,
            is_ai_metadata: false,
            summary_zh: format!("IEND 之后存在 {len} 字节隐藏尾部数据"),
            summary_en: format!("{len} bytes of hidden trailing data after IEND"),
        });
        removable_bytes += len;
    }

    let risk_level = items
        .iter()
        .map(|i| i.risk)
        .max()
        .unwrap_or(PrivacyRisk::Clean);

    PrivacyReport {
        risk_level,
        items,
        removable_bytes,
    }
}

/// Removes privacy-sensitive metadata (`eXIf`, `tIME`, `tEXt`, `zTXt`, `iTXt`, and optionally
/// trailing bytes after `IEND`), optionally keeping AI prompt/workflow chunks intact.
///
/// Returns `(cleaned_document, bytes_saved)`.
pub fn strip_privacy_metadata(
    doc: &PngDocument,
    keep_ai_info: bool,
    strip_trailing: bool,
) -> (PngDocument, usize) {
    let orig_size = document_disk_bytes(doc);
    let entries = extract_text_entries(doc);
    let mut cleaned = doc.clone();

    cleaned.chunks.retain(|chunk| match chunk.chunk_type {
        ChunkType::EXIF | ChunkType::TIME => false,
        ChunkType::TEXT | ChunkType::ZTXT | ChunkType::ITXT => {
            if keep_ai_info {
                entries
                    .iter()
                    .find(|e| e.chunk_id == chunk.id)
                    .map(|e| is_ai_chunk_in_doc(e, &entries))
                    .unwrap_or(false)
            } else {
                false
            }
        }
        _ => true,
    });

    if strip_trailing {
        cleaned.trailing_data.clear();
    }

    let new_size = document_disk_bytes(&cleaned);
    let saved = orig_size.saturating_sub(new_size);
    (cleaned, saved)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ColorType, IhdrInfo};

    fn make_minimal_doc() -> PngDocument {
        let mut doc = PngDocument::new_empty();
        let ihdr = IhdrInfo {
            width: 4,
            height: 4,
            bit_depth: 8,
            color_type: ColorType::Rgba,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        let c1 = build_chunk(&mut doc, ChunkType::IHDR, ihdr.to_bytes().to_vec());
        let c2 = build_chunk(&mut doc, ChunkType::IEND, Vec::new());
        doc.chunks.push(c1);
        doc.chunks.push(c2);
        doc
    }

    fn build_sample_exif_tiff() -> Vec<u8> {
        // Minimal valid Little-Endian TIFF with 2 ASCII tags: Software & Artist
        let mut buf = Vec::new();
        buf.extend_from_slice(b"II"); // Little endian
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes()); // IFD0 offset = 8
        buf.extend_from_slice(&2u16.to_le_bytes()); // 2 entries

        // Value offsets start after IFD0: 8 + 2 + 2*12 + 4 = 38
        let software = b"LovelyPNG Studio\0";
        let artist = b"Alice\0";
        let sw_off = 38u32;
        let art_off = sw_off + software.len() as u32;

        // Entry 1: Software (0x0131)
        buf.extend_from_slice(&0x0131u16.to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes()); // ASCII
        buf.extend_from_slice(&(software.len() as u32).to_le_bytes());
        buf.extend_from_slice(&sw_off.to_le_bytes());

        // Entry 2: Artist (0x013B)
        buf.extend_from_slice(&0x013Bu16.to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes()); // ASCII
        buf.extend_from_slice(&(artist.len() as u32).to_le_bytes());
        buf.extend_from_slice(&art_off.to_le_bytes());

        // Next IFD offset = 0
        buf.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(buf.len(), sw_off as usize);
        buf.extend_from_slice(software);
        buf.extend_from_slice(artist);
        buf
    }

    #[test]
    fn text_ztxt_itxt_and_time_roundtrip() {
        let mut doc = make_minimal_doc();
        let t1 = make_text_chunk(&mut doc, "Author", "Studio");
        let t2 = make_ztxt_chunk(&mut doc, "Notes", "Compressed secret note").unwrap();
        let t3 = make_itxt_chunk(
            &mut doc,
            "Title",
            "你好 LovelyPNG",
            true,
            Some("zh-CN"),
            Some("标题"),
        )
        .unwrap();
        let tm = make_time_chunk(&mut doc, 2026, 12, 9, 8, 30, 45);
        insert_before_iend(&mut doc, t1);
        insert_before_iend(&mut doc, t2);
        insert_before_iend(&mut doc, t3);
        insert_before_iend(&mut doc, tm);

        let entries = extract_text_entries(&doc);
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].keyword, "Author");
        assert_eq!(entries[0].text, "Studio");
        assert!(!entries[0].compressed);

        assert_eq!(entries[1].keyword, "Notes");
        assert_eq!(entries[1].text, "Compressed secret note");
        assert!(entries[1].compressed);

        assert_eq!(entries[2].keyword, "Title");
        assert_eq!(entries[2].text, "你好 LovelyPNG");
        assert!(entries[2].compressed);
        assert_eq!(entries[2].language_tag.as_deref(), Some("zh-CN"));
        assert_eq!(entries[2].translated_keyword.as_deref(), Some("标题"));

        let time_info = parse_time_chunk(&doc).unwrap();
        assert_eq!(time_info.year, 2026);
        assert_eq!(time_info.format_iso(), "2026-12-09 08:30:45 UTC");

        // Update existing iTXt entry and verify preservation
        update_text_entry(&mut doc, entries[2].chunk_id, "Title", "更新后的标题").unwrap();
        let updated = extract_text_entries(&doc);
        assert_eq!(updated[2].text, "更新后的标题");
        assert!(updated[2].compressed);
        assert_eq!(updated[2].language_tag.as_deref(), Some("zh-CN"));
    }

    #[test]
    fn exif_tiff_tags_parse_cleanly() {
        let mut doc = make_minimal_doc();
        let exif = build_chunk(&mut doc, ChunkType::EXIF, build_sample_exif_tiff());
        insert_before_iend(&mut doc, exif);

        let summary = parse_exif_info(&doc).unwrap();
        assert_eq!(summary.byte_order, "Little-Endian (II)");
        assert!(!summary.has_gps);
        assert!(summary
            .tags
            .iter()
            .any(|t| t.name == "Software" && t.value == "LovelyPNG Studio"));
        assert!(summary
            .tags
            .iter()
            .any(|t| t.name == "Artist" && t.value == "Alice"));
    }

    #[test]
    fn ai_extraction_handles_a1111_comfyui_and_novelai() {
        let mut doc = make_minimal_doc();
        let sd = make_text_chunk(
            &mut doc,
            "parameters",
            "sunset alpine lake, studio lighting\nNegative prompt: blurry, watermark\nSteps: 28, Sampler: DPM++ 2M Karras, CFG scale: 7.5, Seed: 424242, Size: 1024x1024, Model: dreamshaperXL",
        );
        let wf = make_itxt_chunk(
            &mut doc,
            "workflow",
            r#"{"nodes":[{"id":1,"type":"KSampler"}]}"#,
            false,
            None,
            None,
        )
        .unwrap();
        let sw = make_text_chunk(&mut doc, "Software", "NovelAI");
        let desc = make_text_chunk(&mut doc, "Description", "Cozy studio illustration");
        insert_before_iend(&mut doc, sd);
        insert_before_iend(&mut doc, wf);
        insert_before_iend(&mut doc, sw);
        insert_before_iend(&mut doc, desc);

        let ai = extract_ai_info(&doc).unwrap();
        assert_eq!(ai.source, AiSource::StableDiffusionA1111);
        assert!(ai.sources_detected.contains(&AiSource::ComfyUi));
        assert!(ai.sources_detected.contains(&AiSource::NovelAi));
        assert_eq!(
            ai.positive_prompt.as_deref(),
            Some("sunset alpine lake, studio lighting")
        );
        assert_eq!(ai.negative_prompt.as_deref(), Some("blurry, watermark"));
        assert_eq!(ai.steps.as_deref(), Some("28"));
        assert_eq!(ai.sampler.as_deref(), Some("DPM++ 2M Karras"));
        assert_eq!(ai.cfg_scale.as_deref(), Some("7.5"));
        assert_eq!(ai.seed.as_deref(), Some("424242"));
        assert_eq!(ai.model.as_deref(), Some("dreamshaperXL"));
        assert!(ai.comfy_workflow_json.as_deref().unwrap().contains('\n'));
        assert_eq!(
            ai.novelai_description.as_deref(),
            Some("Cozy studio illustration")
        );

        // Update SD prompt while preserving Steps/Sampler/Seed
        update_sd_prompt(&mut doc, "cyberpunk cat in rain", "lowres");
        let ai2 = extract_ai_info(&doc).unwrap();
        assert_eq!(ai2.positive_prompt.as_deref(), Some("cyberpunk cat in rain"));
        assert_eq!(ai2.negative_prompt.as_deref(), Some("lowres"));
        assert_eq!(ai2.steps.as_deref(), Some("28"));
        assert_eq!(ai2.seed.as_deref(), Some("424242"));
    }

    #[test]
    fn privacy_scan_and_scrub_with_keep_ai_option() {
        let mut doc = make_minimal_doc();
        let exif = build_chunk(&mut doc, ChunkType::EXIF, build_sample_exif_tiff());
        let sd = make_text_chunk(&mut doc, "parameters", "cute cat\nSteps: 20, Seed: 1");
        let author = make_text_chunk(&mut doc, "Author", "secret@example.com");
        let tm = make_time_chunk(&mut doc, 2026, 12, 9, 10, 0, 0);
        insert_before_iend(&mut doc, exif);
        insert_before_iend(&mut doc, sd);
        insert_before_iend(&mut doc, author);
        insert_before_iend(&mut doc, tm);
        doc.trailing_data = b"HIDDEN".to_vec();

        let report = scan_privacy_report(&doc);
        assert_eq!(report.risk_level, PrivacyRisk::High);
        assert_eq!(report.items.len(), 5);
        assert!(report.removable_bytes > 0);

        // Keep AI info while stripping EXIF, Author, tIME, trailing
        let (keep_ai_doc, saved_partial) = strip_privacy_metadata(&doc, true, true);
        assert!(saved_partial > 0);
        assert!(keep_ai_doc.trailing_data.is_empty());
        assert!(extract_ai_info(&keep_ai_doc).is_some());
        assert!(parse_exif_info(&keep_ai_doc).is_none());
        assert!(parse_time_chunk(&keep_ai_doc).is_none());

        // Full scrub removes everything -> Clean!
        let (full_clean, saved_all) = strip_privacy_metadata(&doc, false, true);
        assert_eq!(saved_all, report.removable_bytes);
        let clean_report = scan_privacy_report(&full_clean);
        assert_eq!(clean_report.risk_level, PrivacyRisk::Clean);
        assert!(clean_report.items.is_empty());
    }

    #[test]
    fn ai_artwork_sample_lights_up_all_extractors_and_privacy_scrubber() {
        let doc = crate::samples::generate_sample_png("ai_artwork").unwrap();
        let ai = extract_ai_info(&doc).expect("ai_artwork should yield AiGenerationInfo");
        assert_eq!(ai.source, AiSource::StableDiffusionA1111);
        assert!(ai.positive_prompt.is_some());
        assert!(ai.negative_prompt.is_some());
        assert!(ai.steps.is_some());
        assert!(ai.comfy_workflow_json.is_some());
        assert!(ai.comfy_prompt_json.is_some());
        assert!(ai.sources_detected.contains(&AiSource::ComfyUi));
        assert!(ai.sources_detected.contains(&AiSource::NovelAi));

        let exif = parse_exif_info(&doc).expect("ai_artwork has eXIf");
        assert!(!exif.tags.is_empty());

        let tm = parse_time_chunk(&doc).expect("ai_artwork has tIME");
        assert_eq!(tm.year, 2026);

        let report = scan_privacy_report(&doc);
        assert_eq!(report.risk_level, PrivacyRisk::High);
        assert!(report.removable_bytes > 0);

        let (scrubbed, saved) = strip_privacy_metadata(&doc, false, true);
        assert_eq!(saved, report.removable_bytes);
        assert_eq!(scan_privacy_report(&scrubbed).risk_level, PrivacyRisk::Clean);
    }
}
