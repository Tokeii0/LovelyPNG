use crate::parser::compute_crc;
use crate::types::{
    ChunkId, ChunkType, ColorType, CoreError, PngChunk, PngDocument, PresetBlockKind,
    PresetBlockSpec,
};

/// Returns metadata descriptors for all 7 built-in draggable preset PNG chunk blocks.
pub fn list_preset_blocks() -> Vec<PresetBlockSpec> {
    vec![
        PresetBlockSpec {
            kind: PresetBlockKind::BrighterGamma,
            chunk_type: ChunkType::GAMA,
            title_zh: "柔和提亮 (gAMA 0.65)",
            title_en: "Brighter Curve (gAMA 0.65)",
            subtitle_zh: "抬高画面中间调亮度，适合观察 gAMA 顺序生效与否",
            subtitle_en: "Lifts midtone brightness; great for testing live gAMA ordering",
            accent_hex: 0xF59E0B,
        },
        PresetBlockSpec {
            kind: PresetBlockKind::DeeperGamma,
            chunk_type: ChunkType::GAMA,
            title_zh: "浓郁深沉 (gAMA 0.35)",
            title_en: "Deeper Curve (gAMA 0.35)",
            subtitle_zh: "压深画面中间调对比，移到 IDAT 后将立即失效",
            subtitle_en: "Deepens rich midtones; loses effect immediately if moved after IDAT",
            accent_hex: 0x8B5CF6,
        },
        PresetBlockSpec {
            kind: PresetBlockKind::CreamBkgd,
            chunk_type: ChunkType::BKGD,
            title_zh: "暖纸衬底 (bKGD 暖米白)",
            title_en: "Warm Paper Matte (bKGD)",
            subtitle_zh: "为透明区域指定暖米白底色 (#FBF7F0)，自动适配当前色彩模式",
            subtitle_en: "Sets warm cream matte (#FBF7F0), auto-adapted to this PNG's color type",
            accent_hex: 0xE5A93C,
        },
        PresetBlockSpec {
            kind: PresetBlockKind::CharcoalBkgd,
            chunk_type: ChunkType::BKGD,
            title_zh: "深炭衬底 (bKGD 深炭灰)",
            title_en: "Charcoal Matte (bKGD)",
            subtitle_zh: "为透明区域指定深炭灰底色 (#181C24)，自动适配当前色彩模式",
            subtitle_en: "Sets dark charcoal matte (#181C24), auto-adapted to this PNG's color type",
            accent_hex: 0x475569,
        },
        PresetBlockSpec {
            kind: PresetBlockKind::StandardSrgb,
            chunk_type: ChunkType::SRGB,
            title_zh: "标准 sRGB 色彩",
            title_en: "Standard sRGB",
            subtitle_zh: "声明 Perceptual 标准 sRGB 色彩空间（1 字节）",
            subtitle_en: "Declares standard sRGB color space with perceptual intent (1 byte)",
            accent_hex: 0x10B981,
        },
        PresetBlockSpec {
            kind: PresetBlockKind::Print300Dpi,
            chunk_type: ChunkType::PHYS,
            title_zh: "300 DPI 打印分辨率",
            title_en: "300 DPI Print (pHYs)",
            subtitle_zh: "写入 11811 像素/米物理尺寸，用于专业印刷排版",
            subtitle_en: "Writes 11,811 px/meter physical density (~300 DPI) for print layout",
            accent_hex: 0x0EA5E9,
        },
        PresetBlockSpec {
            kind: PresetBlockKind::WatermarkText,
            chunk_type: ChunkType::TEXT,
            title_zh: "工作室签名注释 (tEXt)",
            title_en: "Studio Comment (tEXt)",
            subtitle_zh: "插入 Comment: Created with LovelyPNG Studio 元数据",
            subtitle_en: "Inserts Comment: Created with LovelyPNG Studio text metadata",
            accent_hex: 0xEC4899,
        },
    ]
}

fn encode_bkgd_for_doc(rgb: [u8; 3], doc: &PngDocument) -> Vec<u8> {
    let Some(ihdr) = doc.parse_ihdr() else {
        // Fallback: 8-bit RGB 6-byte bKGD
        return vec![0, rgb[0], 0, rgb[1], 0, rgb[2]];
    };

    match ihdr.color_type {
        ColorType::Rgb | ColorType::Rgba => {
            if ihdr.bit_depth == 16 {
                let r16 = (rgb[0] as u16) * 257;
                let g16 = (rgb[1] as u16) * 257;
                let b16 = (rgb[2] as u16) * 257;
                let mut out = Vec::with_capacity(6);
                out.extend_from_slice(&r16.to_be_bytes());
                out.extend_from_slice(&g16.to_be_bytes());
                out.extend_from_slice(&b16.to_be_bytes());
                out
            } else {
                vec![0, rgb[0], 0, rgb[1], 0, rgb[2]]
            }
        }
        ColorType::Grayscale | ColorType::GrayscaleAlpha => {
            let luma =
                ((rgb[0] as u32 * 77 + rgb[1] as u32 * 150 + rgb[2] as u32 * 29) >> 8) as u8;
            let sample: u16 = match ihdr.bit_depth {
                1 => u16::from(luma >= 128),
                2 => ((luma as u16) * 3 + 127) / 255,
                4 => ((luma as u16) * 15 + 127) / 255,
                16 => (luma as u16) * 257,
                _ => luma as u16,
            };
            sample.to_be_bytes().to_vec()
        }
        ColorType::Indexed => {
            let best_index = doc
                .first_chunk(ChunkType::PLTE)
                .map(|plte| {
                    let max_entries = match ihdr.bit_depth {
                        1 => 2usize,
                        2 => 4usize,
                        4 => 16usize,
                        _ => 256usize,
                    };
                    let mut best_idx = 0u8;
                    let mut best_dist = u32::MAX;
                    for (idx, entry) in plte.data.chunks_exact(3).take(max_entries).enumerate() {
                        let dr = entry[0] as i32 - rgb[0] as i32;
                        let dg = entry[1] as i32 - rgb[1] as i32;
                        let db = entry[2] as i32 - rgb[2] as i32;
                        let dist = (dr * dr + dg * dg + db * db) as u32;
                        if dist < best_dist {
                            best_dist = dist;
                            best_idx = idx as u8;
                        }
                    }
                    best_idx
                })
                .unwrap_or(0u8);
            vec![best_index]
        }
    }
}

/// Constructs a valid `PngChunk` (with computed CRC-32) for `kind`, automatically adapting
/// `bKGD` payloads to `doc`'s `ColorType`, bit depth, and `PLTE` palette.
pub fn build_preset_chunk(kind: PresetBlockKind, doc: &PngDocument) -> PngChunk {
    let (chunk_type, data) = match kind {
        PresetBlockKind::BrighterGamma => (ChunkType::GAMA, 65_000u32.to_be_bytes().to_vec()),
        PresetBlockKind::DeeperGamma => (ChunkType::GAMA, 35_000u32.to_be_bytes().to_vec()),
        PresetBlockKind::CreamBkgd => (ChunkType::BKGD, encode_bkgd_for_doc([251, 247, 240], doc)),
        PresetBlockKind::CharcoalBkgd => {
            (ChunkType::BKGD, encode_bkgd_for_doc([24, 28, 36], doc))
        }
        PresetBlockKind::StandardSrgb => (ChunkType::SRGB, vec![0u8]),
        PresetBlockKind::Print300Dpi => {
            let mut buf = Vec::with_capacity(9);
            buf.extend_from_slice(&11_811u32.to_be_bytes());
            buf.extend_from_slice(&11_811u32.to_be_bytes());
            buf.push(1u8); // meters
            (ChunkType::PHYS, buf)
        }
        PresetBlockKind::WatermarkText => (
            ChunkType::TEXT,
            b"Comment\0Created with LovelyPNG Studio".to_vec(),
        ),
    };

    let crc = compute_crc(&chunk_type.0, &data);
    PngChunk {
        id: ChunkId(doc.next_chunk_id),
        chunk_type,
        data,
        crc,
        crc_valid: true,
        original_offset: 0,
    }
}

fn is_pre_plte_chunk(ct: ChunkType) -> bool {
    matches!(
        ct,
        ChunkType::GAMA
            | ChunkType::SRGB
            | ChunkType::ICCP
            | ChunkType::CHRM
            | ChunkType::SBIT
            | ChunkType::CICP
            | ChunkType::MDCV
            | ChunkType::CLLI
    )
}

fn is_post_plte_pre_idat_chunk(ct: ChunkType) -> bool {
    matches!(ct, ChunkType::TRNS | ChunkType::BKGD | ChunkType::HIST)
}

fn is_pre_idat_chunk(ct: ChunkType) -> bool {
    matches!(ct, ChunkType::PHYS | ChunkType::SPLT | ChunkType::ACTL)
}

/// Computes the spec-legal insertion slot in `doc` for a given `ChunkType` (assuming no
/// conflicting singleton of `ct` remains in `doc`).
fn spec_legal_insert_index(doc: &PngDocument, ct: ChunkType) -> usize {
    let len = doc.chunks.len();
    let ihdr_after = doc
        .chunks
        .iter()
        .position(|c| c.chunk_type == ChunkType::IHDR)
        .map(|i| i + 1)
        .unwrap_or(0);
    let first_plte = doc
        .chunks
        .iter()
        .position(|c| c.chunk_type == ChunkType::PLTE);
    let first_idat = doc
        .chunks
        .iter()
        .position(|c| c.chunk_type == ChunkType::IDAT);
    let first_iend = doc
        .chunks
        .iter()
        .position(|c| c.chunk_type == ChunkType::IEND)
        .unwrap_or(len);

    if ct == ChunkType::PLTE {
        // Must appear after IHDR & pre-PLTE chunks, and before tRNS / bKGD / hIST / IDAT / IEND.
        let earliest_post_plte = doc
            .chunks
            .iter()
            .position(|c| {
                is_post_plte_pre_idat_chunk(c.chunk_type)
                    || c.chunk_type == ChunkType::IDAT
                    || c.chunk_type == ChunkType::IEND
            })
            .unwrap_or(first_iend);
        earliest_post_plte.max(ihdr_after).min(len)
    } else if is_pre_plte_chunk(ct) {
        let upper = first_plte
            .into_iter()
            .chain(first_idat)
            .chain(std::iter::once(first_iend))
            .min()
            .unwrap_or(len);
        upper.max(ihdr_after.min(upper)).min(len)
    } else if is_post_plte_pre_idat_chunk(ct) {
        let lower = ihdr_after.max(first_plte.map(|i| i + 1).unwrap_or(0));
        let upper = first_idat.unwrap_or(first_iend).min(first_iend);
        if lower <= upper {
            upper.min(len)
        } else {
            lower.min(len)
        }
    } else if is_pre_idat_chunk(ct) {
        let upper = first_idat.unwrap_or(first_iend).min(first_iend);
        upper.max(ihdr_after.min(upper)).min(len)
    } else {
        // Text, eXIf, tIME, private chunks, etc. go cleanly right before IEND.
        first_iend.min(len)
    }
}

/// Replaces an existing singleton chunk of `chunk.chunk_type` if it already sits in a spec-legal
/// slot, or removes stale/misplaced duplicates and inserts `chunk` in a spec-legal slot.
/// Returns `true` if an existing chunk of the same type was replaced.
fn upsert_singleton_in_legal_slot(doc: &mut PngDocument, chunk: PngChunk) -> bool {
    let ct = chunk.chunk_type;
    let had_existing = doc.chunks.iter().any(|c| c.chunk_type == ct);

    let first_plte = doc
        .chunks
        .iter()
        .position(|c| c.chunk_type == ChunkType::PLTE);
    let first_idat = doc
        .chunks
        .iter()
        .position(|c| c.chunk_type == ChunkType::IDAT);
    let first_iend = doc
        .chunks
        .iter()
        .position(|c| c.chunk_type == ChunkType::IEND)
        .unwrap_or(doc.chunks.len());
    let ihdr_idx = doc
        .chunks
        .iter()
        .position(|c| c.chunk_type == ChunkType::IHDR);

    // Check if the first existing chunk of type `ct` is already in a valid position.
    if let Some(existing_idx) = doc.chunks.iter().position(|c| c.chunk_type == ct) {
        let after_ihdr = ihdr_idx.is_none_or(|h| existing_idx > h);
        let before_iend = existing_idx < first_iend;
        let before_idat = first_idat.is_none_or(|d| existing_idx < d);
        let position_ok = if ct == ChunkType::PLTE {
            let before_post_plte = !doc.chunks[..existing_idx]
                .iter()
                .any(|c| is_post_plte_pre_idat_chunk(c.chunk_type));
            after_ihdr && before_iend && before_idat && before_post_plte
        } else if is_pre_plte_chunk(ct) {
            let before_plte = first_plte.is_none_or(|p| existing_idx < p);
            after_ihdr && before_iend && before_idat && before_plte
        } else if is_post_plte_pre_idat_chunk(ct) {
            let after_plte = first_plte.is_none_or(|p| existing_idx > p);
            after_ihdr && before_iend && before_idat && after_plte
        } else if is_pre_idat_chunk(ct) {
            after_ihdr && before_iend && before_idat
        } else {
            after_ihdr && before_iend
        };

        if position_ok {
            doc.chunks[existing_idx] = chunk;
            // Remove any duplicate chunks of the same singleton type after existing_idx.
            let mut idx = 0usize;
            doc.chunks.retain(|c| {
                let keep = idx == existing_idx || c.chunk_type != ct;
                idx += 1;
                keep
            });
            return true;
        }
    }

    // Either no existing chunk or it was misplaced — remove any old copies and insert legally.
    doc.chunks.retain(|c| c.chunk_type != ct);
    let target_idx = spec_legal_insert_index(doc, ct);
    doc.chunks.insert(target_idx, chunk);
    had_existing
}

/// Applies a preset chunk block to a cloned copy of `doc`.
///
/// - When `insert_index` is `None`, performs smart spec-legal upsert: replaces any existing
///   singleton (`gAMA`, `bKGD`, `sRGB`, `pHYs`) in its valid pre-`IDAT` slot, and appends
///   `tEXt` right before `IEND`.
/// - When `insert_index` is `Some(idx)`, inserts the new preset chunk at `idx` (clamped to
///   `0..=chunks.len()`), enabling Expert/Easy drag-and-drop into arbitrary slots to test
///   order-dependent visual effects live. For the 6 singleton preset kinds, any existing chunk
///   of the same `ChunkType` is removed first (adjusting `idx` by the number of removed chunks
///   before `idx`) so the newly dropped preset is never shadowed by an earlier copy and does not
///   produce duplicate singleton errors; `WatermarkText` (`tEXt`) stays repeatable.
pub fn apply_preset_block_to_doc(
    doc: &PngDocument,
    kind: PresetBlockKind,
    insert_index: Option<usize>,
) -> PngDocument {
    let mut out = doc.clone();
    let mut chunk = build_preset_chunk(kind, &out);
    chunk.id = out.alloc_chunk_id();

    let is_singleton = matches!(
        kind,
        PresetBlockKind::BrighterGamma
            | PresetBlockKind::DeeperGamma
            | PresetBlockKind::CreamBkgd
            | PresetBlockKind::CharcoalBkgd
            | PresetBlockKind::StandardSrgb
            | PresetBlockKind::Print300Dpi
    );

    if let Some(idx) = insert_index {
        let clamped_input = idx.min(out.chunks.len());
        let target_idx = if is_singleton {
            let ct = chunk.chunk_type;
            let removed_before = out.chunks[..clamped_input]
                .iter()
                .filter(|c| c.chunk_type == ct)
                .count();
            out.chunks.retain(|c| c.chunk_type != ct);
            clamped_input
                .saturating_sub(removed_before)
                .min(out.chunks.len())
        } else {
            clamped_input
        };
        out.chunks.insert(target_idx, chunk);
        return out;
    }

    if is_singleton {
        upsert_singleton_in_legal_slot(&mut out, chunk);
    } else {
        let idx = spec_legal_insert_index(&out, ChunkType::TEXT);
        out.chunks.insert(idx, chunk);
    }

    out
}

/// Transfers a chunk from one PNG document into `target` with a fresh `ChunkId` and recomputed
/// CRC-32, returning `(updated_target, message_zh, message_en)`.
///
/// - Rejects `IHDR` and `IEND` cleanly with `CoreError::InvalidChunkData`.
/// - Replaces existing singleton chunks (`gAMA`, `sRGB`, `iCCP`, `cHRM`, `bKGD`, `pHYs`, `tRNS`,
///   `PLTE`, `eXIf`, `tIME`) or inserts them into their spec-legal positions (keeping `tRNS` and
///   `bKGD` after `PLTE` and before `IDAT`).
/// - Appends repeatable metadata/private chunks (`tEXt`, `zTXt`, `iTXt`, private chunks, etc.)
///   cleanly right before `IEND`.
pub fn transfer_chunk_to_doc(
    source: &PngChunk,
    target: &PngDocument,
) -> Result<(PngDocument, String, String), CoreError> {
    let ct = source.chunk_type;
    if ct == ChunkType::IHDR || ct == ChunkType::IEND {
        return Err(CoreError::InvalidChunkData(format!(
            "{} 不可跨图直接覆盖 ({} cannot be transferred across images)",
            ct.display_string(),
            ct.display_string()
        )));
    }

    let mut out = target.clone();
    let new_id = out.alloc_chunk_id();
    let data = source.data.clone();
    let crc = compute_crc(&ct.0, &data);
    let copied = PngChunk {
        id: new_id,
        chunk_type: ct,
        data,
        crc,
        crc_valid: true,
        original_offset: 0,
    };

    let is_singleton = matches!(
        ct,
        ChunkType::GAMA
            | ChunkType::SRGB
            | ChunkType::ICCP
            | ChunkType::CHRM
            | ChunkType::BKGD
            | ChunkType::PHYS
            | ChunkType::TRNS
            | ChunkType::PLTE
            | ChunkType::EXIF
            | ChunkType::TIME
    );

    let code = ct.display_string();
    let (msg_zh, msg_en) = if is_singleton {
        let replaced = upsert_singleton_in_legal_slot(&mut out, copied);
        if replaced {
            (
                format!("已将 {}（{}）跨图复制到目标图片并替换原有块", code, ct.plain_name_zh()),
                format!("Copied {} ({}) and replaced existing chunk in target image", code, ct.plain_name_en()),
            )
        } else {
            (
                format!("已将 {}（{}）跨图插入目标图片的规范位置", code, ct.plain_name_zh()),
                format!("Copied {} ({}) into target image at its spec-legal slot", code, ct.plain_name_en()),
            )
        }
    } else {
        let idx = spec_legal_insert_index(&out, ct);
        out.chunks.insert(idx, copied);
        (
            format!("已将 {}（{}）跨图添加到目标图片（IEND 之前）", code, ct.plain_name_zh()),
            format!("Copied {} ({}) into target image before IEND", code, ct.plain_name_en()),
        )
    };

    Ok((out, msg_zh, msg_en))
}
