use crate::parser::compute_crc;
use crate::types::{
    ChunkType, ColorType, DropRuleResult, EditSafetyMode, IhdrInfo, PngChunk, PngDocument,
    ValidationIssue, ValidationSeverity,
};

const MAX_PNG_DIM: u32 = 0x7FFF_FFFF;

fn is_pre_plte_ancillary(ct: ChunkType) -> bool {
    matches!(
        ct,
        ChunkType::CHRM
            | ChunkType::GAMA
            | ChunkType::ICCP
            | ChunkType::SBIT
            | ChunkType::SRGB
            | ChunkType::CICP
            | ChunkType::MDCV
            | ChunkType::CLLI
    )
}

fn is_post_plte_pre_idat_ancillary(ct: ChunkType) -> bool {
    matches!(ct, ChunkType::TRNS | ChunkType::BKGD | ChunkType::HIST)
}

fn is_pre_idat_only_ancillary(ct: ChunkType) -> bool {
    matches!(ct, ChunkType::PHYS | ChunkType::SPLT | ChunkType::ACTL)
}

fn is_singleton_chunk(ct: ChunkType) -> bool {
    matches!(
        ct,
        ChunkType::IHDR
            | ChunkType::PLTE
            | ChunkType::IEND
            | ChunkType::CHRM
            | ChunkType::GAMA
            | ChunkType::ICCP
            | ChunkType::SBIT
            | ChunkType::SRGB
            | ChunkType::CICP
            | ChunkType::MDCV
            | ChunkType::CLLI
            | ChunkType::BKGD
            | ChunkType::HIST
            | ChunkType::TRNS
            | ChunkType::PHYS
            | ChunkType::TIME
            | ChunkType::EXIF
            | ChunkType::ACTL
    )
}

/// Validates a `PngDocument` against the PNG (ISO/IEC 15948 / 3rd Ed.) and APNG specifications.
pub fn validate_document(doc: &PngDocument) -> Vec<ValidationIssue> {
    let mut issues = Vec::new();

    if !doc.signature_valid {
        issues.push(ValidationIssue::new(
            ValidationSeverity::Error,
            None,
            None,
            "INVALID_SIGNATURE",
            "PNG 文件头 8 字节签名无效（标准签名应为 89 50 4E 47 0D 0A 1A 0A）。",
            "Invalid 8-byte PNG file signature (expected 89 50 4E 47 0D 0A 1A 0A).",
        ));
    }

    if doc.chunks.is_empty() {
        issues.push(ValidationIssue::new(
            ValidationSeverity::Error,
            None,
            None,
            "NO_CHUNKS",
            "文档不包含任何数据块。",
            "Document contains no PNG chunks.",
        ));
        return issues;
    }

    // Track key indices and counts
    let mut ihdr_indices = Vec::new();
    let mut plte_indices = Vec::new();
    let mut idat_indices = Vec::new();
    let mut iend_indices = Vec::new();
    let mut seen_singletons: Vec<(ChunkType, usize)> = Vec::new();
    let mut has_srgb = false;
    let mut has_iccp = false;

    for (idx, chunk) in doc.chunks.iter().enumerate() {
        let ct = chunk.chunk_type;

        // Name validation
        if !ct.is_valid_ascii_name() {
            issues.push(ValidationIssue::new(
                ValidationSeverity::Error,
                Some(chunk.id),
                Some(idx),
                "INVALID_CHUNK_NAME",
                format!("第 {idx} 个块的类型名 `{}` 包含非 ASCII 字母。", ct.display_string()),
                format!("Chunk #{idx} type `{}` contains non-ASCII-letter bytes.", ct.display_string()),
            ));
        } else if !ct.is_reserved_valid() {
            issues.push(ValidationIssue::new(
                ValidationSeverity::Warning,
                Some(chunk.id),
                Some(idx),
                "RESERVED_BIT_SET",
                format!("块 `{}` 第 3 字节为小写，违反 PNG 保留位规范。", ct.display_string()),
                format!("Chunk `{}` has a lowercase 3rd byte (reserved bit must be uppercase).", ct.display_string()),
            ));
        }

        // CRC validation
        let expected_crc = compute_crc(&ct.0, &chunk.data);
        if !chunk.crc_valid || chunk.crc != expected_crc {
            issues.push(ValidationIssue::new(
                ValidationSeverity::Error,
                Some(chunk.id),
                Some(idx),
                "BAD_CRC",
                format!(
                    "块 `{}` 的 CRC-32 校验失败（当前 0x{:08X}，应为 0x{:08X}）。",
                    ct.display_string(),
                    chunk.crc,
                    expected_crc
                ),
                format!(
                    "Chunk `{}` failed CRC-32 check (stored 0x{:08X}, expected 0x{:08X}).",
                    ct.display_string(),
                    chunk.crc,
                    expected_crc
                ),
            ));
        }

        if ct == ChunkType::CGBI {
            issues.push(ValidationIssue::new(
                ValidationSeverity::Warning,
                Some(chunk.id),
                Some(idx),
                "APPLE_CGBI",
                "检测到 Apple 私有 CgBI 块（非标准 iOS 预处理 PNG，部分标准解码器无法直接读取）。",
                "Apple private CgBI chunk detected (non-standard pre-processed iOS PNG).",
            ));
        }

        if ct == ChunkType::IHDR {
            ihdr_indices.push(idx);
        } else if ct == ChunkType::PLTE {
            plte_indices.push(idx);
        } else if ct == ChunkType::IDAT {
            idat_indices.push(idx);
        } else if ct == ChunkType::IEND {
            iend_indices.push(idx);
        }

        if ct == ChunkType::SRGB {
            has_srgb = true;
        }
        if ct == ChunkType::ICCP {
            has_iccp = true;
        }

        if is_singleton_chunk(ct) {
            if let Some((_, first)) = seen_singletons.iter().find(|(t, _)| *t == ct) {
                issues.push(ValidationIssue::new(
                    ValidationSeverity::Error,
                    Some(chunk.id),
                    Some(idx),
                    "DUPLICATE_SINGLETON",
                    format!(
                        "块 `{}` 只能出现一次，但已在第 {first} 项出现过。",
                        ct.display_string()
                    ),
                    format!(
                        "Chunk `{}` must appear at most once (already seen at index {first}).",
                        ct.display_string()
                    ),
                ));
            } else {
                seen_singletons.push((ct, idx));
            }
        }
    }

    // IHDR validation
    let mut parsed_ihdr: Option<IhdrInfo> = None;
    if ihdr_indices.is_empty() {
        issues.push(ValidationIssue::new(
            ValidationSeverity::Error,
            None,
            None,
            "MISSING_IHDR",
            "缺少必要的 IHDR 图像头块。",
            "Missing critical IHDR image header chunk.",
        ));
    } else {
        let ihdr_idx = ihdr_indices[0];
        let ihdr_chunk = &doc.chunks[ihdr_idx];
        if ihdr_idx != 0 {
            issues.push(ValidationIssue::new(
                ValidationSeverity::Error,
                Some(ihdr_chunk.id),
                Some(ihdr_idx),
                "IHDR_NOT_FIRST",
                "IHDR 必须是 PNG 文件的第一个数据块。",
                "IHDR must be the very first chunk in the PNG file.",
            ));
        }
        match IhdrInfo::from_bytes(&ihdr_chunk.data) {
            Ok(info) => {
                if info.width == 0 || info.width > MAX_PNG_DIM || info.height == 0 || info.height > MAX_PNG_DIM {
                    issues.push(ValidationIssue::new(
                        ValidationSeverity::Error,
                        Some(ihdr_chunk.id),
                        Some(ihdr_idx),
                        "IHDR_INVALID_DIMENSIONS",
                        format!("IHDR 尺寸无效：{}x{}（宽高必须大于 0 且 ≤ 2^31-1）。", info.width, info.height),
                        format!("Invalid IHDR dimensions: {}x{} (must be 1..=2^31-1).", info.width, info.height),
                    ));
                }
                if !info.color_type.is_valid_bit_depth(info.bit_depth) {
                    issues.push(ValidationIssue::new(
                        ValidationSeverity::Error,
                        Some(ihdr_chunk.id),
                        Some(ihdr_idx),
                        "IHDR_INVALID_BIT_DEPTH",
                        format!(
                            "色彩模式 {} 不支持 {} 位色深。",
                            info.color_type.label_zh(),
                            info.bit_depth
                        ),
                        format!(
                            "Bit depth {} is invalid for color type {}.",
                            info.bit_depth,
                            info.color_type.label_en()
                        ),
                    ));
                }
                if info.compression != 0 {
                    issues.push(ValidationIssue::new(
                        ValidationSeverity::Error,
                        Some(ihdr_chunk.id),
                        Some(ihdr_idx),
                        "IHDR_INVALID_COMPRESSION",
                        format!("IHDR 压缩方法值 {} 无效（PNG 标准仅允许 0）。", info.compression),
                        format!("Invalid IHDR compression method {} (must be 0).", info.compression),
                    ));
                }
                if info.filter != 0 {
                    issues.push(ValidationIssue::new(
                        ValidationSeverity::Error,
                        Some(ihdr_chunk.id),
                        Some(ihdr_idx),
                        "IHDR_INVALID_FILTER",
                        format!("IHDR 滤波方法值 {} 无效（PNG 标准仅允许 0）。", info.filter),
                        format!("Invalid IHDR filter method {} (must be 0).", info.filter),
                    ));
                }
                if info.interlace > 1 {
                    issues.push(ValidationIssue::new(
                        ValidationSeverity::Error,
                        Some(ihdr_chunk.id),
                        Some(ihdr_idx),
                        "IHDR_INVALID_INTERLACE",
                        format!("IHDR 交错方式值 {} 无效（仅允许 0=无交错 或 1=Adam7）。", info.interlace),
                        format!("Invalid IHDR interlace method {} (must be 0 or 1).", info.interlace),
                    ));
                }
                parsed_ihdr = Some(info);
            }
            Err(err) => {
                issues.push(ValidationIssue::new(
                    ValidationSeverity::Error,
                    Some(ihdr_chunk.id),
                    Some(ihdr_idx),
                    "INVALID_IHDR",
                    format!("IHDR 数据解析失败：{err}"),
                    format!("Failed to parse IHDR chunk: {err}"),
                ));
            }
        }
    }

    // IEND validation
    if iend_indices.is_empty() {
        issues.push(ValidationIssue::new(
            ValidationSeverity::Error,
            None,
            None,
            "MISSING_IEND",
            "缺少文件结束块 IEND。",
            "Missing critical IEND end-of-image chunk.",
        ));
    } else {
        let last_idx = doc.chunks.len() - 1;
        for &iend_idx in &iend_indices {
            let chunk = &doc.chunks[iend_idx];
            if iend_idx != last_idx {
                issues.push(ValidationIssue::new(
                    ValidationSeverity::Error,
                    Some(chunk.id),
                    Some(iend_idx),
                    "IEND_NOT_LAST",
                    "IEND 必须是 PNG 文件的最后一个数据块。",
                    "IEND must be the final chunk in the PNG file.",
                ));
            }
            if !chunk.data.is_empty() {
                issues.push(ValidationIssue::new(
                    ValidationSeverity::Error,
                    Some(chunk.id),
                    Some(iend_idx),
                    "IEND_NON_EMPTY",
                    format!("IEND 数据长度必须为 0 字节，当前为 {} 字节。", chunk.data.len()),
                    format!("IEND chunk must have 0 data bytes, got {}.", chunk.data.len()),
                ));
            }
        }
    }

    // Trailing data after IEND
    if !doc.trailing_data.is_empty() {
        issues.push(ValidationIssue::new(
            ValidationSeverity::Warning,
            None,
            None,
            "TRAILING_DATA_AFTER_IEND",
            format!(
                "检测到 IEND 之后存在 {} 字节的隐藏尾部数据（可能是附加文件、隐写载体或未清理残留）。",
                doc.trailing_data.len()
            ),
            format!(
                "Detected {} bytes of hidden trailing data after IEND (possible polyglot payload or leftover bytes).",
                doc.trailing_data.len()
            ),
        ));
    }

    // IDAT presence & contiguity
    let first_idat = idat_indices.first().copied();
    let last_idat = idat_indices.last().copied();
    if idat_indices.is_empty() {
        issues.push(ValidationIssue::new(
            ValidationSeverity::Error,
            None,
            None,
            "MISSING_IDAT",
            "缺少 IDAT 压缩像素数据块。",
            "Missing critical IDAT image data chunk.",
        ));
    } else if idat_indices.len() > 1 {
        for pair in idat_indices.windows(2) {
            if pair[1] != pair[0] + 1 {
                let bad_idx = pair[1];
                let bad_chunk = &doc.chunks[bad_idx];
                issues.push(ValidationIssue::new(
                    ValidationSeverity::Error,
                    Some(bad_chunk.id),
                    Some(bad_idx),
                    "NON_CONTIGUOUS_IDAT",
                    "多个 IDAT 数据块必须紧密连续排列，中间不能夹杂其他数据块。",
                    "Multiple IDAT chunks must appear consecutively with no intervening chunks.",
                ));
                break;
            }
        }
    }

    // PLTE validation
    let plte_idx = plte_indices.first().copied();
    let mut plte_entries: Option<usize> = None;
    if let Some(p_idx) = plte_idx {
        let p_chunk = &doc.chunks[p_idx];
        if p_chunk.data.is_empty()
            || !p_chunk.data.len().is_multiple_of(3)
            || p_chunk.data.len() > 768
        {
            issues.push(ValidationIssue::new(
                ValidationSeverity::Error,
                Some(p_chunk.id),
                Some(p_idx),
                "INVALID_PLTE_LENGTH",
                format!(
                    "PLTE 调色板长度 {} 无效（必须是 3 的正整数倍且 ≤ 768 字节）。",
                    p_chunk.data.len()
                ),
                format!(
                    "Invalid PLTE length {} (must be a non-zero multiple of 3 and <= 768 bytes).",
                    p_chunk.data.len()
                ),
            ));
        } else {
            let count = p_chunk.data.len() / 3;
            plte_entries = Some(count);
            if let Some(ihdr) = parsed_ihdr {
                if ihdr.color_type == ColorType::Indexed
                    && ihdr.color_type.is_valid_bit_depth(ihdr.bit_depth)
                {
                    let max_entries = 1usize << ihdr.bit_depth;
                    if count > max_entries {
                        issues.push(ValidationIssue::new(
                            ValidationSeverity::Warning,
                            Some(p_chunk.id),
                            Some(p_idx),
                            "PLTE_EXCEEDS_BIT_DEPTH",
                            format!(
                                "PLTE 包含 {count} 种颜色，超过了 {} 位索引色允许的最大值 {max_entries}。",
                                ihdr.bit_depth
                            ),
                            format!(
                                "PLTE contains {count} entries, exceeding the {max_entries} limit for {}-bit indexed color.",
                                ihdr.bit_depth
                            ),
                        ));
                    }
                }
            }
        }

        if let Some(ihdr) = parsed_ihdr {
            if matches!(ihdr.color_type, ColorType::Grayscale | ColorType::GrayscaleAlpha) {
                issues.push(ValidationIssue::new(
                    ValidationSeverity::Error,
                    Some(p_chunk.id),
                    Some(p_idx),
                    "PLTE_FORBIDDEN_FOR_GRAYSCALE",
                    "灰度模式 PNG 不允许包含 PLTE 调色板块。",
                    "PLTE chunk must not appear in Grayscale or Grayscale+Alpha PNG images.",
                ));
            }
        }

        if let Some(f_idat) = first_idat {
            if p_idx > f_idat {
                issues.push(ValidationIssue::new(
                    ValidationSeverity::Error,
                    Some(p_chunk.id),
                    Some(p_idx),
                    "PLTE_AFTER_IDAT",
                    "PLTE 调色板必须位于第一个 IDAT 块之前。",
                    "PLTE chunk must appear before the first IDAT chunk.",
                ));
            }
        }
    } else if let Some(ihdr) = parsed_ihdr {
        if ihdr.color_type == ColorType::Indexed {
            issues.push(ValidationIssue::new(
                ValidationSeverity::Error,
                None,
                None,
                "MISSING_PLTE",
                "索引色（Indexed）PNG 必须包含 PLTE 调色板块。",
                "Indexed-color PNG requires a PLTE palette chunk.",
            ));
        }
    }

    if has_srgb && has_iccp {
        issues.push(ValidationIssue::new(
            ValidationSeverity::Warning,
            None,
            None,
            "SRGB_AND_ICCP_BOTH_PRESENT",
            "同时存在 sRGB 与 iCCP 块：PNG 规范建议仅保留其一以避免色彩空间冲突。",
            "Both sRGB and iCCP chunks are present; PNG spec advises keeping only one.",
        ));
    }

    // Ancillary ordering & payload checks
    for (idx, chunk) in doc.chunks.iter().enumerate() {
        let ct = chunk.chunk_type;

        if is_pre_plte_ancillary(ct) {
            if let Some(p_idx) = plte_idx {
                if idx > p_idx {
                    issues.push(ValidationIssue::new(
                        ValidationSeverity::Error,
                        Some(chunk.id),
                        Some(idx),
                        "CHUNK_MUST_PRECEDE_PLTE",
                        format!("块 `{}` 必须位于 PLTE 调色板之前。", ct.display_string()),
                        format!("Chunk `{}` must appear before PLTE.", ct.display_string()),
                    ));
                }
            }
            if let Some(f_idat) = first_idat {
                if idx > f_idat {
                    issues.push(ValidationIssue::new(
                        ValidationSeverity::Error,
                        Some(chunk.id),
                        Some(idx),
                        "CHUNK_MUST_PRECEDE_IDAT",
                        format!("块 `{}` 必须位于第一个 IDAT 块之前。", ct.display_string()),
                        format!("Chunk `{}` must appear before the first IDAT.", ct.display_string()),
                    ));
                }
            }
        } else if is_post_plte_pre_idat_ancillary(ct) {
            if let Some(p_idx) = plte_idx {
                if idx < p_idx {
                    issues.push(ValidationIssue::new(
                        ValidationSeverity::Error,
                        Some(chunk.id),
                        Some(idx),
                        "CHUNK_MUST_FOLLOW_PLTE",
                        format!("块 `{}` 必须位于 PLTE 调色板之后。", ct.display_string()),
                        format!("Chunk `{}` must appear after PLTE.", ct.display_string()),
                    ));
                }
            }
            if let Some(f_idat) = first_idat {
                if idx > f_idat {
                    issues.push(ValidationIssue::new(
                        ValidationSeverity::Error,
                        Some(chunk.id),
                        Some(idx),
                        "CHUNK_MUST_PRECEDE_IDAT",
                        format!("块 `{}` 必须位于第一个 IDAT 块之前。", ct.display_string()),
                        format!("Chunk `{}` must appear before the first IDAT.", ct.display_string()),
                    ));
                }
            }
        } else if is_pre_idat_only_ancillary(ct) {
            if let Some(f_idat) = first_idat {
                if idx > f_idat {
                    issues.push(ValidationIssue::new(
                        ValidationSeverity::Error,
                        Some(chunk.id),
                        Some(idx),
                        "CHUNK_MUST_PRECEDE_IDAT",
                        format!("块 `{}` 必须位于第一个 IDAT 块之前。", ct.display_string()),
                        format!("Chunk `{}` must appear before the first IDAT.", ct.display_string()),
                    ));
                }
            }
        }

        // Payload structure checks for standard ancillary chunks
        match ct {
            ChunkType::TRNS => {
                if let Some(ihdr) = parsed_ihdr {
                    match ihdr.color_type {
                        ColorType::GrayscaleAlpha | ColorType::Rgba => {
                            issues.push(ValidationIssue::new(
                                ValidationSeverity::Error,
                                Some(chunk.id),
                                Some(idx),
                                "TRNS_FORBIDDEN_WITH_ALPHA",
                                "含 Alpha 通道的图片不应再包含 tRNS 块。",
                                "tRNS chunk is prohibited for images that already have an alpha channel.",
                            ));
                        }
                        ColorType::Grayscale if chunk.data.len() != 2 => {
                            issues.push(ValidationIssue::new(
                                ValidationSeverity::Error,
                                Some(chunk.id),
                                Some(idx),
                                "INVALID_TRNS_LENGTH",
                                format!("灰度图的 tRNS 长度必须为 2 字节，当前为 {}。", chunk.data.len()),
                                format!("Grayscale tRNS must be 2 bytes, got {}.", chunk.data.len()),
                            ));
                        }
                        ColorType::Rgb if chunk.data.len() != 6 => {
                            issues.push(ValidationIssue::new(
                                ValidationSeverity::Error,
                                Some(chunk.id),
                                Some(idx),
                                "INVALID_TRNS_LENGTH",
                                format!("RGB 图的 tRNS 长度必须为 6 字节，当前为 {}。", chunk.data.len()),
                                format!("RGB tRNS must be 6 bytes, got {}.", chunk.data.len()),
                            ));
                        }
                        ColorType::Indexed => {
                            if let Some(entries) = plte_entries {
                                if chunk.data.len() > entries {
                                    issues.push(ValidationIssue::new(
                                        ValidationSeverity::Error,
                                        Some(chunk.id),
                                        Some(idx),
                                        "INVALID_TRNS_LENGTH",
                                        format!(
                                            "索引色 tRNS 长度 ({}) 不能超过 PLTE 颜色数 ({entries})。",
                                            chunk.data.len()
                                        ),
                                        format!(
                                            "Indexed tRNS length ({}) exceeds PLTE entry count ({entries}).",
                                            chunk.data.len()
                                        ),
                                    ));
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            ChunkType::GAMA => {
                if chunk.data.len() != 4 {
                    issues.push(ValidationIssue::new(
                        ValidationSeverity::Error,
                        Some(chunk.id),
                        Some(idx),
                        "INVALID_GAMA_LENGTH",
                        format!("gAMA 块长度必须为 4 字节，当前为 {}。", chunk.data.len()),
                        format!("gAMA chunk must be 4 bytes, got {}.", chunk.data.len()),
                    ));
                }
            }
            ChunkType::SRGB => {
                if chunk.data.len() != 1 || chunk.data[0] > 3 {
                    issues.push(ValidationIssue::new(
                        ValidationSeverity::Error,
                        Some(chunk.id),
                        Some(idx),
                        "INVALID_SRGB",
                        "sRGB 块必须为 1 字节且渲染意图值在 0..=3 之间。",
                        "sRGB chunk must be 1 byte with rendering intent in 0..=3.",
                    ));
                }
            }
            ChunkType::CHRM => {
                if chunk.data.len() != 32 {
                    issues.push(ValidationIssue::new(
                        ValidationSeverity::Error,
                        Some(chunk.id),
                        Some(idx),
                        "INVALID_CHRM_LENGTH",
                        format!("cHRM 块长度必须为 32 字节，当前为 {}。", chunk.data.len()),
                        format!("cHRM chunk must be 32 bytes, got {}.", chunk.data.len()),
                    ));
                }
            }
            ChunkType::PHYS => {
                if chunk.data.len() != 9 || chunk.data[8] > 1 {
                    issues.push(ValidationIssue::new(
                        ValidationSeverity::Error,
                        Some(chunk.id),
                        Some(idx),
                        "INVALID_PHYS",
                        "pHYs 块必须为 9 字节且单位标识为 0（未知）或 1（米）。",
                        "pHYs chunk must be 9 bytes with unit specifier 0 or 1.",
                    ));
                }
            }
            ChunkType::TIME => {
                if chunk.data.len() != 7 {
                    issues.push(ValidationIssue::new(
                        ValidationSeverity::Error,
                        Some(chunk.id),
                        Some(idx),
                        "INVALID_TIME_LENGTH",
                        format!("tIME 块长度必须为 7 字节，当前为 {}。", chunk.data.len()),
                        format!("tIME chunk must be 7 bytes, got {}.", chunk.data.len()),
                    ));
                }
            }
            ChunkType::BKGD => {
                if let Some(ihdr) = parsed_ihdr {
                    let expected = match ihdr.color_type {
                        ColorType::Indexed => 1,
                        ColorType::Grayscale | ColorType::GrayscaleAlpha => 2,
                        ColorType::Rgb | ColorType::Rgba => 6,
                    };
                    if chunk.data.len() != expected {
                        issues.push(ValidationIssue::new(
                            ValidationSeverity::Error,
                            Some(chunk.id),
                            Some(idx),
                            "INVALID_BKGD_LENGTH",
                            format!(
                                "当前色彩模式下 bKGD 长度应为 {expected} 字节，实际为 {}。",
                                chunk.data.len()
                            ),
                            format!(
                                "bKGD length for this color type must be {expected} bytes, got {}.",
                                chunk.data.len()
                            ),
                        ));
                    } else if ihdr.color_type == ColorType::Indexed {
                        if let Some(entries) = plte_entries {
                            if (chunk.data[0] as usize) >= entries {
                                issues.push(ValidationIssue::new(
                                    ValidationSeverity::Error,
                                    Some(chunk.id),
                                    Some(idx),
                                    "BKGD_INDEX_OUT_OF_RANGE",
                                    format!(
                                        "bKGD 调色板索引 {} 超出 PLTE 范围 (0..{entries})。",
                                        chunk.data[0]
                                    ),
                                    format!(
                                        "bKGD palette index {} is out of PLTE bounds (0..{entries}).",
                                        chunk.data[0]
                                    ),
                                ));
                            }
                        }
                    }
                }
            }
            ChunkType::HIST => {
                if let Some(entries) = plte_entries {
                    if chunk.data.len() != entries * 2 {
                        issues.push(ValidationIssue::new(
                            ValidationSeverity::Error,
                            Some(chunk.id),
                            Some(idx),
                            "INVALID_HIST_LENGTH",
                            format!(
                                "hIST 长度 ({}) 必须等于 2 × PLTE 颜色数 ({})。",
                                chunk.data.len(),
                                entries * 2
                            ),
                            format!(
                                "hIST length ({}) must equal 2 * PLTE entries ({}).",
                                chunk.data.len(),
                                entries * 2
                            ),
                        ));
                    }
                } else {
                    issues.push(ValidationIssue::new(
                        ValidationSeverity::Error,
                        Some(chunk.id),
                        Some(idx),
                        "HIST_WITHOUT_PLTE",
                        "存在 hIST 块但缺少 PLTE 调色板。",
                        "hIST chunk present without a PLTE chunk.",
                    ));
                }
            }
            _ => {}
        }
    }

    // APNG validation
    validate_apng(doc, parsed_ihdr, last_idat, &mut issues);

    issues
}

fn validate_apng(
    doc: &PngDocument,
    ihdr: Option<IhdrInfo>,
    last_idat: Option<usize>,
    issues: &mut Vec<ValidationIssue>,
) {
    let actl = doc
        .chunks
        .iter()
        .enumerate()
        .find(|(_, c)| c.chunk_type == ChunkType::ACTL);

    let mut expected_frames: Option<u32> = None;
    if let Some((idx, chunk)) = actl {
        if chunk.data.len() != 8 {
            issues.push(ValidationIssue::new(
                ValidationSeverity::Error,
                Some(chunk.id),
                Some(idx),
                "INVALID_ACTL_LENGTH",
                format!("APNG acTL 块必须为 8 字节，当前为 {}。", chunk.data.len()),
                format!("APNG acTL chunk must be 8 bytes, got {}.", chunk.data.len()),
            ));
        } else {
            let num_frames = u32::from_be_bytes([
                chunk.data[0],
                chunk.data[1],
                chunk.data[2],
                chunk.data[3],
            ]);
            if num_frames == 0 {
                issues.push(ValidationIssue::new(
                    ValidationSeverity::Error,
                    Some(chunk.id),
                    Some(idx),
                    "APNG_ZERO_FRAMES",
                    "APNG acTL 声明的帧数不能为 0。",
                    "APNG acTL num_frames must be >= 1.",
                ));
            }
            expected_frames = Some(num_frames);
        }
    }

    let mut next_seq: u32 = 0;
    let mut fctl_count: u32 = 0;
    let mut has_apng_chunks = false;

    for (idx, chunk) in doc.chunks.iter().enumerate() {
        match chunk.chunk_type {
            ChunkType::FCTL => {
                has_apng_chunks = true;
                fctl_count += 1;
                if chunk.data.len() != 26 {
                    issues.push(ValidationIssue::new(
                        ValidationSeverity::Error,
                        Some(chunk.id),
                        Some(idx),
                        "INVALID_FCTL_LENGTH",
                        format!("APNG fcTL 块必须为 26 字节，当前为 {}。", chunk.data.len()),
                        format!("APNG fcTL chunk must be 26 bytes, got {}.", chunk.data.len()),
                    ));
                    continue;
                }
                let seq = u32::from_be_bytes([
                    chunk.data[0],
                    chunk.data[1],
                    chunk.data[2],
                    chunk.data[3],
                ]);
                if seq != next_seq {
                    issues.push(ValidationIssue::new(
                        ValidationSeverity::Error,
                        Some(chunk.id),
                        Some(idx),
                        "APNG_BAD_SEQUENCE",
                        format!("APNG 序列号不连续：期望 {next_seq}，实际为 {seq}。"),
                        format!("APNG sequence number mismatch: expected {next_seq}, got {seq}."),
                    ));
                }
                next_seq = seq.saturating_add(1);

                let fw = u32::from_be_bytes([
                    chunk.data[4],
                    chunk.data[5],
                    chunk.data[6],
                    chunk.data[7],
                ]);
                let fh = u32::from_be_bytes([
                    chunk.data[8],
                    chunk.data[9],
                    chunk.data[10],
                    chunk.data[11],
                ]);
                let fx = u32::from_be_bytes([
                    chunk.data[12],
                    chunk.data[13],
                    chunk.data[14],
                    chunk.data[15],
                ]);
                let fy = u32::from_be_bytes([
                    chunk.data[16],
                    chunk.data[17],
                    chunk.data[18],
                    chunk.data[19],
                ]);
                let dispose_op = chunk.data[24];
                let blend_op = chunk.data[25];

                if fw == 0 || fh == 0 {
                    issues.push(ValidationIssue::new(
                        ValidationSeverity::Error,
                        Some(chunk.id),
                        Some(idx),
                        "APNG_ZERO_FRAME_SIZE",
                        "APNG fcTL 帧宽高必须大于 0。",
                        "APNG fcTL width and height must be > 0.",
                    ));
                }
                if let Some(info) = ihdr {
                    if fx.saturating_add(fw) > info.width || fy.saturating_add(fh) > info.height {
                        issues.push(ValidationIssue::new(
                            ValidationSeverity::Error,
                            Some(chunk.id),
                            Some(idx),
                            "APNG_FRAME_OUT_OF_BOUNDS",
                            format!(
                                "APNG fcTL 帧区域 ({fx},{fy} {fw}x{fh}) 超出画布尺寸 {}x{}。",
                                info.width, info.height
                            ),
                            format!(
                                "APNG fcTL frame rect ({fx},{fy} {fw}x{fh}) exceeds canvas {}x{}.",
                                info.width, info.height
                            ),
                        ));
                    }
                }
                if dispose_op > 2 || blend_op > 1 {
                    issues.push(ValidationIssue::new(
                        ValidationSeverity::Error,
                        Some(chunk.id),
                        Some(idx),
                        "APNG_INVALID_OPS",
                        format!("APNG fcTL 处置/混合方式无效 (dispose={dispose_op}, blend={blend_op})。"),
                        format!("Invalid APNG fcTL ops (dispose={dispose_op}, blend={blend_op})."),
                    ));
                }
            }
            ChunkType::FDAT => {
                has_apng_chunks = true;
                if let Some(l_idat) = last_idat {
                    if idx < l_idat {
                        issues.push(ValidationIssue::new(
                            ValidationSeverity::Error,
                            Some(chunk.id),
                            Some(idx),
                            "FDAT_BEFORE_IDAT",
                            "APNG fdAT 帧数据块必须位于 IDAT 块之后。",
                            "APNG fdAT chunk must appear after IDAT.",
                        ));
                    }
                }
                if chunk.data.len() < 4 {
                    issues.push(ValidationIssue::new(
                        ValidationSeverity::Error,
                        Some(chunk.id),
                        Some(idx),
                        "INVALID_FDAT_LENGTH",
                        "APNG fdAT 块长度至少需要 4 字节（序列号）。",
                        "APNG fdAT chunk must be at least 4 bytes (sequence number).",
                    ));
                    continue;
                }
                let seq = u32::from_be_bytes([
                    chunk.data[0],
                    chunk.data[1],
                    chunk.data[2],
                    chunk.data[3],
                ]);
                if seq != next_seq {
                    issues.push(ValidationIssue::new(
                        ValidationSeverity::Error,
                        Some(chunk.id),
                        Some(idx),
                        "APNG_BAD_SEQUENCE",
                        format!("APNG fdAT 序列号不连续：期望 {next_seq}，实际为 {seq}。"),
                        format!("APNG fdAT sequence number mismatch: expected {next_seq}, got {seq}."),
                    ));
                }
                next_seq = seq.saturating_add(1);
            }
            _ => {}
        }
    }

    if has_apng_chunks && actl.is_none() {
        issues.push(ValidationIssue::new(
            ValidationSeverity::Warning,
            None,
            None,
            "APNG_MISSING_ACTL",
            "存在 fcTL/fdAT 动画块但缺少 acTL 动画控制头。",
            "Found APNG fcTL/fdAT chunks without an acTL animation control header.",
        ));
    }

    if let Some(exp) = expected_frames {
        if fctl_count != exp {
            issues.push(ValidationIssue::new(
                ValidationSeverity::Error,
                actl.map(|(_, c)| c.id),
                actl.map(|(i, _)| i),
                "APNG_FRAME_COUNT_MISMATCH",
                format!("acTL 声明有 {exp} 帧，但实际检测到 {fctl_count} 个 fcTL 帧头。"),
                format!("acTL declares {exp} frames, but found {fctl_count} fcTL chunks."),
            ));
        }
    }
}

/// Evaluates whether dragging the chunk at `from_idx` to `desired_idx` obeys PNG ordering rules
/// under the selected `EditSafetyMode`.
///
/// - `EditSafetyMode::Guided`: snaps invalid drops to the nearest spec-legal slot (`snapped = true`)
///   with a friendly bilingual explanation.
/// - `EditSafetyMode::ExpertWarn`: rejects invalid drops (`allowed = false`) with a clear explanation.
/// - `EditSafetyMode::FreeExperiment`: allows any drop (`allowed = true`) while still reporting the
///   specification violation (`violation = Some(...)`) for experimentation and glitch labs.
pub fn evaluate_chunk_drop(
    doc: &PngDocument,
    from_idx: usize,
    desired_idx: usize,
    mode: EditSafetyMode,
) -> DropRuleResult {
    if doc.chunks.is_empty() || from_idx >= doc.chunks.len() {
        return DropRuleResult {
            allowed: false,
            target_index: from_idx,
            snapped: false,
            violation: Some(ValidationIssue::new(
                ValidationSeverity::Error,
                None,
                Some(from_idx),
                "DROP_OUT_OF_BOUNDS",
                "拖拽源数据块索引越界。",
                "Source chunk index is out of bounds.",
            )),
        };
    }

    let clamped_desired = desired_idx.min(doc.chunks.len() - 1);
    if from_idx == clamped_desired {
        return DropRuleResult {
            allowed: true,
            target_index: clamped_desired,
            snapped: false,
            violation: None,
        };
    }

    let moving = &doc.chunks[from_idx];
    let remaining: Vec<&PngChunk> = doc
        .chunks
        .iter()
        .enumerate()
        .filter_map(|(i, c)| if i == from_idx { None } else { Some(c) })
        .collect();

    let (valid_slots, reason_code, reason_zh, reason_en) =
        compute_legal_slots(&remaining, moving.chunk_type);

    if valid_slots.contains(&clamped_desired) {
        return DropRuleResult {
            allowed: true,
            target_index: clamped_desired,
            snapped: false,
            violation: None,
        };
    }

    let make_issue = |severity: ValidationSeverity, zh_extra: Option<String>, en_extra: Option<String>| {
        let zh = match zh_extra {
            Some(extra) => format!("{reason_zh}{extra}"),
            None => reason_zh.to_string(),
        };
        let en = match en_extra {
            Some(extra) => format!("{reason_en}{extra}"),
            None => reason_en.to_string(),
        };
        ValidationIssue::new(
            severity,
            Some(moving.id),
            Some(clamped_desired),
            reason_code,
            zh,
            en,
        )
    };

    match mode {
        EditSafetyMode::Guided => {
            if let Some(&nearest) = valid_slots
                .iter()
                .min_by_key(|&&slot| slot.abs_diff(clamped_desired))
            {
                let issue = make_issue(
                    ValidationSeverity::Info,
                    Some(format!(" 已自动吸附到合法位置 #{nearest}。")),
                    Some(format!(" Snapped to nearest valid slot #{nearest}.")),
                );
                DropRuleResult {
                    allowed: true,
                    target_index: nearest,
                    snapped: true,
                    violation: Some(issue),
                }
            } else {
                DropRuleResult {
                    allowed: false,
                    target_index: from_idx,
                    snapped: false,
                    violation: Some(make_issue(ValidationSeverity::Warning, None, None)),
                }
            }
        }
        EditSafetyMode::ExpertWarn => DropRuleResult {
            allowed: false,
            target_index: from_idx,
            snapped: false,
            violation: Some(make_issue(ValidationSeverity::Error, None, None)),
        },
        EditSafetyMode::FreeExperiment => DropRuleResult {
            allowed: true,
            target_index: clamped_desired,
            snapped: false,
            violation: Some(make_issue(
                ValidationSeverity::Warning,
                Some("（自由实验模式已放行该排布）".to_string()),
                Some(" (Allowed in Free Experiment mode)".to_string()),
            )),
        },
    }
}

fn compute_legal_slots(
    remaining: &[&PngChunk],
    ct: ChunkType,
) -> (Vec<usize>, &'static str, &'static str, &'static str) {
    let max_pos = remaining.len();
    let ihdr_idx = remaining
        .iter()
        .position(|c| c.chunk_type == ChunkType::IHDR);
    let iend_idx = remaining
        .iter()
        .rposition(|c| c.chunk_type == ChunkType::IEND);
    let plte_idx = remaining
        .iter()
        .position(|c| c.chunk_type == ChunkType::PLTE);
    let first_idat = remaining
        .iter()
        .position(|c| c.chunk_type == ChunkType::IDAT);
    let last_idat = remaining
        .iter()
        .rposition(|c| c.chunk_type == ChunkType::IDAT);

    // Base legal bounds [min_idx..=max_idx] after IHDR and before IEND.
    let base_min = ihdr_idx.map(|i| i + 1).unwrap_or(0);
    let base_max = iend_idx.unwrap_or(max_pos);

    match ct {
        ChunkType::IHDR => (
            vec![0],
            "RULE_IHDR_FIRST",
            "IHDR 图像头必须固定在最顶部（位置 0）。",
            "IHDR image header must stay at position 0.",
        ),
        ChunkType::IEND => (
            vec![max_pos],
            "RULE_IEND_LAST",
            "IEND 结束块必须固定在最末尾。",
            "IEND end-of-image chunk must stay at the very end.",
        ),
        ChunkType::IDAT => {
            if let (Some(f), Some(l)) = (first_idat, last_idat) {
                let slots: Vec<usize> = (f..=l + 1).filter(|&s| s >= base_min && s <= base_max).collect();
                (
                    slots,
                    "RULE_IDAT_CONTIGUOUS",
                    "所有 IDAT 像素块必须彼此连续相邻。",
                    "All IDAT pixel chunks must stay contiguous.",
                )
            } else {
                // Only IDAT: must come after PLTE and pre-IDAT ancillaries, before fdAT and IEND.
                let mut lo = base_min;
                let mut hi = base_max;
                for (i, c) in remaining.iter().enumerate() {
                    if c.chunk_type == ChunkType::PLTE
                        || is_pre_plte_ancillary(c.chunk_type)
                        || is_post_plte_pre_idat_ancillary(c.chunk_type)
                        || is_pre_idat_only_ancillary(c.chunk_type)
                    {
                        lo = lo.max(i + 1);
                    }
                    if c.chunk_type == ChunkType::FDAT {
                        hi = hi.min(i);
                    }
                }
                let slots = if lo <= hi { (lo..=hi).collect() } else { Vec::new() };
                (
                    slots,
                    "RULE_IDAT_ORDER",
                    "IDAT 必须位于 PLTE 及色彩/透明辅助块之后、fdAT 与 IEND 之前。",
                    "IDAT must be placed after PLTE and pre-IDAT ancillary chunks, and before fdAT/IEND.",
                )
            }
        }
        ChunkType::PLTE => {
            let mut lo = base_min;
            let mut hi = base_max;
            if let Some(f) = first_idat {
                hi = hi.min(f);
            }
            for (i, c) in remaining.iter().enumerate() {
                if is_pre_plte_ancillary(c.chunk_type) {
                    lo = lo.max(i + 1);
                }
                if is_post_plte_pre_idat_ancillary(c.chunk_type) {
                    hi = hi.min(i);
                }
            }
            let slots = if lo <= hi { (lo..=hi).collect() } else { Vec::new() };
            (
                slots,
                "RULE_PLTE_ORDER",
                "PLTE 调色板必须位于色彩配置块之后、tRNS/bKGD 与 IDAT 之前。",
                "PLTE palette must appear after color chunks and before tRNS/bKGD and IDAT.",
            )
        }
        _ if is_pre_plte_ancillary(ct) => {
            let mut hi = base_max;
            if let Some(p) = plte_idx {
                hi = hi.min(p);
            }
            if let Some(f) = first_idat {
                hi = hi.min(f);
            }
            let slots = if base_min <= hi {
                (base_min..=hi).collect()
            } else {
                Vec::new()
            };
            (
                slots,
                "RULE_PRE_PLTE_ORDER",
                "色彩/伽马类辅助块必须位于 IHDR 之后、PLTE 和 IDAT 之前。",
                "Color/gamma chunks must appear after IHDR and before PLTE and IDAT.",
            )
        }
        _ if is_post_plte_pre_idat_ancillary(ct) => {
            let mut lo = base_min;
            if let Some(p) = plte_idx {
                lo = lo.max(p + 1);
            }
            let mut hi = base_max;
            if let Some(f) = first_idat {
                hi = hi.min(f);
            }
            let slots = if lo <= hi { (lo..=hi).collect() } else { Vec::new() };
            (
                slots,
                "RULE_POST_PLTE_PRE_IDAT",
                "tRNS / bKGD / hIST 必须位于 PLTE 之后、第一个 IDAT 之前。",
                "tRNS / bKGD / hIST must appear after PLTE and before the first IDAT.",
            )
        }
        _ if is_pre_idat_only_ancillary(ct) => {
            let mut hi = base_max;
            if let Some(f) = first_idat {
                hi = hi.min(f);
            }
            let slots = if base_min <= hi {
                (base_min..=hi).collect()
            } else {
                Vec::new()
            };
            (
                slots,
                "RULE_PRE_IDAT_ORDER",
                "该辅助块（pHYs / sPLT / acTL）必须位于 IHDR 之后、第一个 IDAT 之前。",
                "This ancillary chunk (pHYs / sPLT / acTL) must appear after IHDR and before IDAT.",
            )
        }
        ChunkType::FDAT => {
            let lo = last_idat.map(|l| l + 1).unwrap_or(base_min).max(base_min);
            let slots = if lo <= base_max {
                (lo..=base_max).collect()
            } else {
                Vec::new()
            };
            (
                slots,
                "RULE_FDAT_AFTER_IDAT",
                "APNG fdAT 帧数据块必须位于 IDAT 之后、IEND 之前。",
                "APNG fdAT chunks must appear after IDAT and before IEND.",
            )
        }
        _ => {
            // General ancillary / metadata / text / private chunks:
            // anywhere after IHDR and before IEND, EXCEPT splitting a contiguous IDAT run!
            let mut slots = Vec::new();
            for pos in base_min..=base_max {
                if let (Some(f), Some(l)) = (first_idat, last_idat) {
                    if pos > f && pos <= l {
                        continue;
                    }
                }
                slots.push(pos);
            }
            (
                slots,
                "RULE_GENERAL_ANCILLARY",
                "文本/元数据块必须位于 IHDR 之后、IEND 之前，且不能插在连续的 IDAT 块中间。",
                "Ancillary/metadata chunks must stay between IHDR and IEND and cannot split consecutive IDAT chunks.",
            )
        }
    }
}
