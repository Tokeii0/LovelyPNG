use crate::types::{
    ChannelView, ChunkType, ColorType, CoreError, DecodeOutput, IhdrInfo, NativeSampleBuffer,
    OrderEffectNote, PixelInspectorSample, PngDocument, PreviewOptions, RgbaImageBuffer,
};
use flate2::write::ZlibEncoder;
use flate2::{Compression, Decompress, FlushDecompress, Status};
use std::io::Write;

const MAX_DECODE_PIXELS: u64 = 64_000_000; // ~256 MB RGBA safety cap
const MAX_DECODE_RAW_BYTES: usize = 512 * 1024 * 1024; // Hard cap on uncompressed scanline buffer

const ADAM7_X_START: [u32; 7] = [0, 4, 0, 2, 0, 1, 0];
const ADAM7_X_STEP: [u32; 7] = [8, 8, 4, 4, 2, 2, 1];
const ADAM7_Y_START: [u32; 7] = [0, 0, 4, 0, 2, 0, 1];
const ADAM7_Y_STEP: [u32; 7] = [8, 8, 8, 4, 4, 2, 2];

/// Raw decoded pixel output before display post-processing (`PreviewOptions`).
/// Exposed publicly so APNG and Forensics modules can reuse the exact same decoder core.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawDecodedImage {
    pub image: RgbaImageBuffer,
    pub native_samples: Option<NativeSampleBuffer>,
    pub raw_scanline_filters: Vec<u8>,
    pub palette_indices: Option<Vec<u8>>,
    pub warnings: Vec<String>,
}

/// Filter selection strategy for PNG scanline encoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FilterStrategy {
    /// Use one fixed PNG filter (`0..=4`) for every scanline.
    Fixed(u8),
    /// Use an explicit PNG filter byte per scanline (`rows.len()` entries; defaults to 0 if shorter).
    PerRow(Vec<u8>),
    /// Pick whichever filter (`0..=4`) minimizes the sum of absolute signed bytes on each scanline.
    AdaptiveMinSum,
}

#[inline]
pub fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let a = a as i32;
    let b = b as i32;
    let c = c as i32;
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

struct StreamScanResult<'a> {
    ihdr: IhdrInfo,
    palette_rgb: Option<Vec<[u8; 3]>>,
    fallback_palette: Option<Vec<[u8; 3]>>,
    used_grayscale_fallback: bool,
    trns_raw: Option<Vec<u8>>,
    gamma: Option<f32>,
    bkgd_rgb: Option<[u8; 3]>,
    phys: Option<(u32, u32, u8)>,
    has_srgb: Option<u8>,
    has_iccp: Option<String>,
    idat_slices: Vec<&'a [u8]>,
    warnings: Vec<String>,
    order_notes: Vec<OrderEffectNote>,
}

fn validate_ihdr_for_decode(ihdr: &IhdrInfo) -> Result<u64, CoreError> {
    if ihdr.width == 0 || ihdr.height == 0 {
        return Err(CoreError::InvalidIhdr(format!(
            "Dimensions must be non-zero, got {}x{}",
            ihdr.width, ihdr.height
        )));
    }
    let pixel_count = (ihdr.width as u64).saturating_mul(ihdr.height as u64);
    if pixel_count > MAX_DECODE_PIXELS {
        return Err(CoreError::ImageTooLarge {
            width: ihdr.width,
            height: ihdr.height,
        });
    }
    if !ihdr.color_type.is_valid_bit_depth(ihdr.bit_depth) {
        return Err(CoreError::InvalidIhdr(format!(
            "Unsupported bit depth {} for color type {:?}",
            ihdr.bit_depth, ihdr.color_type
        )));
    }
    if ihdr.compression != 0 || ihdr.filter != 0 || ihdr.interlace > 1 {
        return Err(CoreError::InvalidIhdr(format!(
            "Unsupported IHDR flags (compression={}, filter={}, interlace={})",
            ihdr.compression, ihdr.filter, ihdr.interlace
        )));
    }
    Ok(pixel_count)
}

fn build_grayscale_fallback_palette(ihdr: &IhdrInfo, doc: &PngDocument) -> Vec<[u8; 3]> {
    // If a misplaced or muted PLTE exists anywhere in the document, match its entry span so
    // small palettes (e.g. 16 colors stored in 8-bit indexed mode) map visibly across 0..=255.
    let hint_count = doc
        .first_chunk(ChunkType::PLTE)
        .map(|p| p.data.len() / 3)
        .filter(|&n| (2..=256).contains(&n))
        .unwrap_or(match ihdr.bit_depth {
            1 => 2,
            2 => 4,
            4 => 16,
            _ => 256,
        });

    let mut pal = Vec::with_capacity(256);
    for i in 0..256usize {
        let v = if i < hint_count {
            ((i * 255) / (hint_count - 1).max(1)) as u8
        } else {
            i as u8
        };
        pal.push([v, v, v]);
    }
    pal
}

fn scan_document_stream<'a>(
    doc: &'a PngDocument,
    options: &PreviewOptions,
) -> Result<StreamScanResult<'a>, CoreError> {
    let ihdr_chunk = doc
        .chunks
        .iter()
        .find(|c| {
            c.chunk_type == ChunkType::IHDR && !options.disabled_chunk_ids.contains(&c.id)
        })
        .ok_or(CoreError::MissingIhdr)?;
    let ihdr = IhdrInfo::from_bytes(&ihdr_chunk.data)?;
    validate_ihdr_for_decode(&ihdr)?;

    let mut warnings = Vec::new();
    if !doc.signature_valid {
        warnings.push("PNG signature is invalid; decoding chunks anyway.".to_string());
    }

    let mut order_notes = Vec::new();
    let mut seen_idat = false;
    let mut seen_non_idat_after_idat = false;
    let mut reported_non_contiguous_idat = false;
    let mut hit_iend = false;
    let mut idat_after_iend_count = 0usize;
    let mut ancillary_after_iend: Vec<ChunkType> = Vec::new();
    let mut muted_idat_count = 0usize;
    let mut active_chunk_pos = 0usize;
    let mut reported_ihdr_misplaced = false;

    let mut palette_rgb: Option<Vec<[u8; 3]>> = None;
    let mut seen_plte_before_idat = false;
    let mut plte_after_idat = false;
    let mut plte_muted = false;

    let mut trns_raw: Option<Vec<u8>> = None;
    let mut gamma: Option<f32> = None;
    let mut bkgd_rgb: Option<[u8; 3]> = None;
    let mut phys: Option<(u32, u32, u8)> = None;
    let mut has_srgb: Option<u8> = None;
    let mut has_iccp: Option<String> = None;

    let mut idat_slices: Vec<&'a [u8]> = Vec::new();

    for chunk in &doc.chunks {
        let ct = chunk.chunk_type;
        if options.disabled_chunk_ids.contains(&chunk.id) {
            match ct {
                ChunkType::PLTE => plte_muted = true,
                ChunkType::IDAT => muted_idat_count += 1,
                ChunkType::TRNS => order_notes.push(OrderEffectNote {
                    title_zh: "tRNS 透明块已屏蔽".to_string(),
                    title_en: "tRNS transparency muted".to_string(),
                    detail_zh: "透明块 tRNS 已被临时屏蔽，透明像素当前按不透明显示".to_string(),
                    detail_en: "Transparency chunk tRNS is muted; transparent pixels render opaque"
                        .to_string(),
                    is_error: false,
                    chunk_type: Some(ChunkType::TRNS),
                }),
                ChunkType::GAMA => order_notes.push(OrderEffectNote {
                    title_zh: "gAMA 亮度曲线已屏蔽".to_string(),
                    title_en: "gAMA curve muted".to_string(),
                    detail_zh: "亮度曲线 gAMA 已被临时屏蔽，当前按默认伽马显示".to_string(),
                    detail_en: "Gamma curve gAMA is muted; using default display gamma".to_string(),
                    is_error: false,
                    chunk_type: Some(ChunkType::GAMA),
                }),
                ChunkType::BKGD => order_notes.push(OrderEffectNote {
                    title_zh: "bKGD 背景色已屏蔽".to_string(),
                    title_en: "bKGD matte muted".to_string(),
                    detail_zh: "默认衬底颜色 bKGD 已被临时屏蔽".to_string(),
                    detail_en: "Default background matte bKGD is muted".to_string(),
                    is_error: false,
                    chunk_type: Some(ChunkType::BKGD),
                }),
                ChunkType::SRGB => order_notes.push(OrderEffectNote {
                    title_zh: "sRGB 色彩块已屏蔽".to_string(),
                    title_en: "sRGB tag muted".to_string(),
                    detail_zh: "色彩空间标记 sRGB 已被临时屏蔽".to_string(),
                    detail_en: "sRGB color space chunk is muted".to_string(),
                    is_error: false,
                    chunk_type: Some(ChunkType::SRGB),
                }),
                ChunkType::ICCP => order_notes.push(OrderEffectNote {
                    title_zh: "iCCP 色彩配置已屏蔽".to_string(),
                    title_en: "iCCP profile muted".to_string(),
                    detail_zh: "ICC 色彩配置文件 iCCP 已被临时屏蔽".to_string(),
                    detail_en: "ICC color profile chunk iCCP is muted".to_string(),
                    is_error: false,
                    chunk_type: Some(ChunkType::ICCP),
                }),
                ChunkType::PHYS => order_notes.push(OrderEffectNote {
                    title_zh: "pHYs 打印尺寸已屏蔽".to_string(),
                    title_en: "pHYs DPI muted".to_string(),
                    detail_zh: "物理打印尺寸 pHYs 已被临时屏蔽".to_string(),
                    detail_en: "Physical pixel size chunk pHYs is muted".to_string(),
                    is_error: false,
                    chunk_type: Some(ChunkType::PHYS),
                }),
                _ => {}
            }
            continue;
        }

        if hit_iend {
            if ct == ChunkType::IDAT {
                idat_after_iend_count += 1;
            } else {
                ancillary_after_iend.push(ct);
            }
            continue;
        }

        if ct == ChunkType::IHDR && active_chunk_pos > 0 && !reported_ihdr_misplaced {
            reported_ihdr_misplaced = true;
            order_notes.push(OrderEffectNote {
                title_zh: "IHDR 未位于首位".to_string(),
                title_en: "IHDR is not the first chunk".to_string(),
                detail_zh: "图像基础信息块 IHDR 必须位于 PNG 首位，严格解码器会拒读此顺序"
                    .to_string(),
                detail_en:
                    "IHDR must be the very first chunk; strict PNG decoders reject this ordering"
                        .to_string(),
                is_error: true,
                chunk_type: Some(ChunkType::IHDR),
            });
        }
        active_chunk_pos += 1;

        if ct == ChunkType::IEND {
            hit_iend = true;
            continue;
        }

        if ct == ChunkType::IDAT {
            if seen_idat && seen_non_idat_after_idat && !reported_non_contiguous_idat {
                reported_non_contiguous_idat = true;
                order_notes.push(OrderEffectNote {
                    title_zh: "IDAT 像素块非连续".to_string(),
                    title_en: "Non-contiguous IDAT chunks".to_string(),
                    detail_zh: "像素块 IDAT 被其他块打断（非连续），严格解码器会报错".to_string(),
                    detail_en:
                        "IDAT chunks are interrupted by another chunk (non-contiguous); strict decoders reject this"
                            .to_string(),
                    is_error: true,
                    chunk_type: Some(ChunkType::IDAT),
                });
            }
            seen_idat = true;
            idat_slices.push(&chunk.data);
            continue;
        }

        if seen_idat {
            seen_non_idat_after_idat = true;
            match ct {
                ChunkType::PLTE => {
                    plte_after_idat = true;
                    order_notes.push(OrderEffectNote {
                        title_zh: "PLTE 位于 IDAT 之后".to_string(),
                        title_en: "PLTE appears after IDAT".to_string(),
                        detail_zh: "调色板 PLTE 位于像素块 IDAT 之后，解码器读取像素时找不到色表，画面退化为原始索引灰度".to_string(),
                        detail_en: "PLTE appears after IDAT — decoder cannot map palette indices, falling back to raw grayscale indices".to_string(),
                        is_error: true,
                        chunk_type: Some(ChunkType::PLTE),
                    });
                }
                ChunkType::TRNS => {
                    order_notes.push(OrderEffectNote {
                        title_zh: "tRNS 位于 IDAT 之后（已失效）".to_string(),
                        title_en: "tRNS after IDAT (ignored)".to_string(),
                        detail_zh: "透明块 tRNS 位于 IDAT 之后，透明通道已失效".to_string(),
                        detail_en:
                            "Transparency chunk tRNS appears after IDAT — transparency is disabled"
                                .to_string(),
                        is_error: true,
                        chunk_type: Some(ChunkType::TRNS),
                    });
                }
                ChunkType::GAMA => {
                    order_notes.push(OrderEffectNote {
                        title_zh: "gAMA 位于 IDAT 之后（已失效）".to_string(),
                        title_en: "gAMA after IDAT (ignored)".to_string(),
                        detail_zh: "亮度曲线 gAMA 移至 IDAT 之后，画面亮度调整已失效".to_string(),
                        detail_en:
                            "Gamma curve gAMA appears after IDAT — brightness curve was ignored"
                                .to_string(),
                        is_error: true,
                        chunk_type: Some(ChunkType::GAMA),
                    });
                }
                ChunkType::BKGD => {
                    order_notes.push(OrderEffectNote {
                        title_zh: "bKGD 位于 IDAT 之后（已失效）".to_string(),
                        title_en: "bKGD after IDAT (ignored)".to_string(),
                        detail_zh: "衬底颜色 bKGD 移至 IDAT 之后，透明底色已失效".to_string(),
                        detail_en:
                            "Background matte bKGD appears after IDAT — matte color was ignored"
                                .to_string(),
                        is_error: true,
                        chunk_type: Some(ChunkType::BKGD),
                    });
                }
                ChunkType::SRGB => {
                    order_notes.push(OrderEffectNote {
                        title_zh: "sRGB 位于 IDAT 之后（已失效）".to_string(),
                        title_en: "sRGB after IDAT (ignored)".to_string(),
                        detail_zh: "色彩空间标记 sRGB 移至 IDAT 之后，流式解码器已忽略".to_string(),
                        detail_en:
                            "Color space chunk sRGB appears after IDAT and was ignored by the stream decoder"
                                .to_string(),
                        is_error: true,
                        chunk_type: Some(ChunkType::SRGB),
                    });
                }
                ChunkType::ICCP => {
                    order_notes.push(OrderEffectNote {
                        title_zh: "iCCP 位于 IDAT 之后（已失效）".to_string(),
                        title_en: "iCCP after IDAT (ignored)".to_string(),
                        detail_zh: "ICC 色彩配置 iCCP 移至 IDAT 之后，流式解码器已忽略".to_string(),
                        detail_en:
                            "ICC profile chunk iCCP appears after IDAT and was ignored by the stream decoder"
                                .to_string(),
                        is_error: true,
                        chunk_type: Some(ChunkType::ICCP),
                    });
                }
                ChunkType::CHRM => {
                    order_notes.push(OrderEffectNote {
                        title_zh: "cHRM 位于 IDAT 之后（已失效）".to_string(),
                        title_en: "cHRM after IDAT (ignored)".to_string(),
                        detail_zh: "原色色度坐标 cHRM 移至 IDAT 之后，流式解码器已忽略".to_string(),
                        detail_en:
                            "Chromaticity chunk cHRM appears after IDAT and was ignored by the stream decoder"
                                .to_string(),
                        is_error: true,
                        chunk_type: Some(ChunkType::CHRM),
                    });
                }
                ChunkType::PHYS => {
                    order_notes.push(OrderEffectNote {
                        title_zh: "pHYs 位于 IDAT 之后（已失效）".to_string(),
                        title_en: "pHYs after IDAT (ignored)".to_string(),
                        detail_zh: "物理打印尺寸 pHYs 移至 IDAT 之后，DPI 设置已失效".to_string(),
                        detail_en:
                            "Physical pixel size chunk pHYs appears after IDAT and was ignored"
                                .to_string(),
                        is_error: true,
                        chunk_type: Some(ChunkType::PHYS),
                    });
                }
                _ => {}
            }
            continue;
        }

        // Pre-IDAT chunks (order-faithful streaming evaluation)
        match ct {
            ChunkType::PLTE => {
                if palette_rgb.is_none() {
                    if chunk.data.len() % 3 != 0 {
                        warnings.push(format!(
                            "PLTE length {} is not divisible by 3; trailing bytes ignored.",
                            chunk.data.len()
                        ));
                    }
                    let entries: Vec<[u8; 3]> = chunk
                        .data
                        .chunks_exact(3)
                        .map(|c| [c[0], c[1], c[2]])
                        .collect();
                    palette_rgb = Some(entries);
                    seen_plte_before_idat = true;
                }
            }
            ChunkType::TRNS => {
                if ihdr.color_type == ColorType::Indexed && !seen_plte_before_idat {
                    order_notes.push(OrderEffectNote {
                        title_zh: "tRNS 位于 PLTE 之前（已失效）".to_string(),
                        title_en: "tRNS before PLTE (ignored)".to_string(),
                        detail_zh: "透明块 tRNS 位于 PLTE 之前，无法匹配调色板索引，透明通道已失效"
                            .to_string(),
                        detail_en: "Transparency chunk tRNS appears before PLTE — cannot map palette alpha, transparency disabled".to_string(),
                        is_error: true,
                        chunk_type: Some(ChunkType::TRNS),
                    });
                } else if trns_raw.is_none() {
                    trns_raw = Some(chunk.data.clone());
                }
            }
            ChunkType::GAMA => {
                if gamma.is_none() && chunk.data.len() == 4 {
                    let raw = u32::from_be_bytes([
                        chunk.data[0],
                        chunk.data[1],
                        chunk.data[2],
                        chunk.data[3],
                    ]);
                    if raw > 0 {
                        gamma = Some(raw as f32 / 100_000.0);
                    }
                }
            }
            ChunkType::BKGD => {
                if ihdr.color_type == ColorType::Indexed && !seen_plte_before_idat {
                    order_notes.push(OrderEffectNote {
                        title_zh: "bKGD 位于 PLTE 之前（已失效）".to_string(),
                        title_en: "bKGD before PLTE (ignored)".to_string(),
                        detail_zh: "衬底颜色 bKGD 位于 PLTE 之前，无法解析调色板索引，底色已失效"
                            .to_string(),
                        detail_en:
                            "Background matte bKGD appears before PLTE — cannot resolve palette index"
                                .to_string(),
                        is_error: true,
                        chunk_type: Some(ChunkType::BKGD),
                    });
                } else if bkgd_rgb.is_none() {
                    bkgd_rgb = parse_bkgd(&ihdr, &chunk.data, palette_rgb.as_deref());
                }
            }
            ChunkType::PHYS => {
                if phys.is_none() && chunk.data.len() == 9 {
                    let x = u32::from_be_bytes([
                        chunk.data[0],
                        chunk.data[1],
                        chunk.data[2],
                        chunk.data[3],
                    ]);
                    let y = u32::from_be_bytes([
                        chunk.data[4],
                        chunk.data[5],
                        chunk.data[6],
                        chunk.data[7],
                    ]);
                    phys = Some((x, y, chunk.data[8]));
                }
            }
            ChunkType::SRGB => {
                if has_srgb.is_none() {
                    has_srgb = chunk.data.first().copied();
                }
            }
            ChunkType::ICCP => {
                if has_iccp.is_none() {
                    let end = chunk
                        .data
                        .iter()
                        .position(|&b| b == 0)
                        .unwrap_or(chunk.data.len());
                    has_iccp = Some(String::from_utf8_lossy(&chunk.data[..end]).into_owned());
                }
            }
            _ => {}
        }
    }

    if idat_after_iend_count > 0 {
        order_notes.push(OrderEffectNote {
            title_zh: format!("{idat_after_iend_count} 个 IDAT 位于 IEND 之后"),
            title_en: format!("{idat_after_iend_count} IDAT chunk(s) after IEND"),
            detail_zh: format!(
                "有 {idat_after_iend_count} 个像素块 (IDAT) 位于结束标记 IEND 之后，解码器已提前停止读取"
            ),
            detail_en: format!(
                "{idat_after_iend_count} IDAT chunk(s) lie after IEND and were ignored by the stream decoder"
            ),
            is_error: true,
            chunk_type: Some(ChunkType::IEND),
        });
    }

    if !ancillary_after_iend.is_empty() {
        let names: Vec<String> = ancillary_after_iend
            .iter()
            .take(5)
            .map(|c| c.display_string())
            .collect();
        let suffix = if ancillary_after_iend.len() > 5 {
            format!(" 等 {} 个块", ancillary_after_iend.len())
        } else {
            String::new()
        };
        let suffix_en = if ancillary_after_iend.len() > 5 {
            format!(" (+{} more)", ancillary_after_iend.len() - 5)
        } else {
            String::new()
        };
        let affects_visuals = ancillary_after_iend.iter().any(|ct| {
            matches!(
                *ct,
                ChunkType::PLTE
                    | ChunkType::TRNS
                    | ChunkType::GAMA
                    | ChunkType::BKGD
                    | ChunkType::SRGB
                    | ChunkType::ICCP
                    | ChunkType::CHRM
                    | ChunkType::PHYS
            )
        });
        order_notes.push(OrderEffectNote {
            title_zh: format!("{} 个数据块位于 IEND 之后", ancillary_after_iend.len()),
            title_en: format!("{} chunk(s) after IEND", ancillary_after_iend.len()),
            detail_zh: format!(
                "数据块 {}{} 位于结束标记 IEND 之后，流式解码器已提前停止并忽略它们",
                names.join(", "),
                suffix
            ),
            detail_en: format!(
                "Chunk(s) {}{} appear after IEND and were ignored by the stream decoder",
                names.join(", "),
                suffix_en
            ),
            is_error: affects_visuals,
            chunk_type: Some(ChunkType::IEND),
        });
    }

    if muted_idat_count > 0 {
        order_notes.push(OrderEffectNote {
            title_zh: format!("已屏蔽 {muted_idat_count} 个 IDAT 块"),
            title_en: format!("{muted_idat_count} IDAT chunk(s) muted"),
            detail_zh: format!(
                "当前有 {muted_idat_count} 个像素数据块被临时屏蔽，解码器仅读取剩余像素流"
            ),
            detail_en: format!(
                "{muted_idat_count} IDAT chunk(s) are muted; decoder reads only remaining pixel stream"
            ),
            is_error: true,
            chunk_type: Some(ChunkType::IDAT),
        });
    }

    let mut fallback_palette = None;
    let mut used_grayscale_fallback = false;
    if ihdr.color_type == ColorType::Indexed && palette_rgb.as_ref().is_none_or(|p| p.is_empty()) {
        used_grayscale_fallback = true;
        fallback_palette = Some(build_grayscale_fallback_palette(&ihdr, doc));
        if !plte_after_idat {
            if plte_muted {
                order_notes.push(OrderEffectNote {
                    title_zh: "PLTE 调色板已屏蔽（灰度退化）".to_string(),
                    title_en: "PLTE palette muted (grayscale fallback)".to_string(),
                    detail_zh: "调色板 PLTE 已被临时屏蔽，画面退化为原始索引灰度".to_string(),
                    detail_en:
                        "PLTE palette chunk is muted — rendering raw grayscale palette indices"
                            .to_string(),
                    is_error: true,
                    chunk_type: Some(ChunkType::PLTE),
                });
            } else {
                order_notes.push(OrderEffectNote {
                    title_zh: "缺少调色板 PLTE（灰度退化）".to_string(),
                    title_en: "Missing PLTE palette (grayscale fallback)".to_string(),
                    detail_zh: "索引色 PNG 缺少有效调色板 PLTE，画面退化为原始索引灰度".to_string(),
                    detail_en:
                        "Indexed PNG has no active PLTE before IDAT — rendering raw grayscale palette indices"
                            .to_string(),
                    is_error: true,
                    chunk_type: Some(ChunkType::PLTE),
                });
            }
        }
    }

    if idat_slices.is_empty() {
        return Err(CoreError::MissingIdat);
    }

    Ok(StreamScanResult {
        ihdr,
        palette_rgb,
        fallback_palette,
        used_grayscale_fallback,
        trns_raw,
        gamma,
        bkgd_rgb,
        phys,
        has_srgb,
        has_iccp,
        idat_slices,
        warnings,
        order_notes,
    })
}

fn concat_idat_slices(slices: &[&[u8]]) -> Vec<u8> {
    let total: usize = slices.iter().map(|s| s.len()).sum();
    let mut out = Vec::with_capacity(total);
    for s in slices {
        out.extend_from_slice(s);
    }
    out
}

fn slices_equal_concat(a: &[&[u8]], b: &[&[u8]]) -> bool {
    let total_a: usize = a.iter().map(|s| s.len()).sum();
    let total_b: usize = b.iter().map(|s| s.len()).sum();
    if total_a != total_b {
        return false;
    }
    let mut ia = 0usize;
    let mut oa = 0usize;
    let mut ib = 0usize;
    let mut ob = 0usize;
    while ia < a.len() && ib < b.len() {
        if oa == a[ia].len() {
            ia += 1;
            oa = 0;
            continue;
        }
        if ob == b[ib].len() {
            ib += 1;
            ob = 0;
            continue;
        }
        let n = (a[ia].len() - oa).min(b[ib].len() - ob);
        if a[ia][oa..oa + n] != b[ib][ob..ob + n] {
            return false;
        }
        oa += n;
        ob += n;
    }
    true
}

#[inline]
fn is_identity_gamma(gamma: Option<f32>) -> bool {
    match gamma.filter(|&g| g > 0.0 && g.is_finite()) {
        None => true,
        Some(g) => (1.0f32 / (g * 2.2f32) - 1.0f32).abs() <= 1e-3,
    }
}

fn downscale_palette_indices_fast(
    indices: &[u8],
    src_w: u32,
    src_h: u32,
    new_w: u32,
    new_h: u32,
) -> Vec<u8> {
    let mut out = vec![0u8; (new_w as usize).saturating_mul(new_h as usize)];
    let sw = src_w as usize;
    let dw = new_w as usize;
    let dh = new_h as usize;
    for dy in 0..dh {
        let sy = ((dy as u64) * (src_h as u64) / (new_h as u64)) as usize;
        let src_row = sy * sw;
        let dst_row = dy * dw;
        for dx in 0..dw {
            let sx = ((dx as u64) * (src_w as u64) / (new_w as u64)) as usize;
            if let Some(&v) = indices.get(src_row + sx) {
                out[dst_row + dx] = v;
            }
        }
    }
    out
}

fn downscale_native_samples_fast(
    buf: &NativeSampleBuffer,
    new_w: u32,
    new_h: u32,
) -> NativeSampleBuffer {
    let mut out = NativeSampleBuffer::new_zeroed(new_w, new_h, buf.color_type, buf.bit_depth);
    let ch = buf.channels_per_pixel as usize;
    if ch == 0 || buf.width == 0 || buf.height == 0 || new_w == 0 || new_h == 0 {
        return out;
    }
    let sw = buf.width as usize;
    let dw = new_w as usize;
    let dh = new_h as usize;
    for dy in 0..dh {
        let sy = ((dy as u64) * (buf.height as u64) / (new_h as u64)) as usize;
        let src_row = sy * sw;
        let dst_row = dy * dw;
        for dx in 0..dw {
            let sx = ((dx as u64) * (buf.width as u64) / (new_w as u64)) as usize;
            let s_off = (src_row + sx) * ch;
            let d_off = (dst_row + dx) * ch;
            if s_off + ch <= buf.samples.len() && d_off + ch <= out.samples.len() {
                out.samples[d_off..d_off + ch].copy_from_slice(&buf.samples[s_off..s_off + ch]);
            }
        }
    }
    out
}

/// Decodes a `PngDocument` into an RGBA8 preview plus rich chunk metadata, faithfully simulating
/// PNG streaming chunk-order rules, non-destructive chunk muting, and partial IDAT recovery.
pub fn decode_document(
    doc: &PngDocument,
    options: &PreviewOptions,
) -> Result<DecodeOutput, CoreError> {
    let mut scan = scan_document_stream(doc, options)?;
    let idat_bytes = concat_idat_slices(&scan.idat_slices);
    let active_palette = scan
        .palette_rgb
        .as_deref()
        .or(scan.fallback_palette.as_deref());

    let outcome = decode_idat_stream_internal(
        &scan.ihdr,
        &idat_bytes,
        active_palette,
        scan.trns_raw.as_deref(),
        options.apply_trns,
        PartialDecodeMode::DiagnosticOverlay,
    )?;
    let mut raw = outcome.raw;
    let partial_rows = outcome.partial_rows;
    scan.warnings.append(&mut raw.warnings);

    if let Some((rec, total)) = partial_rows {
        scan.order_notes.push(OrderEffectNote {
            title_zh: format!("像素流在第 {rec} / {total} 行中断"),
            title_en: format!("IDAT stream broke at row {rec} / {total}"),
            detail_zh: format!(
                "像素流在第 {rec} / {total} 行中断（IDAT 乱序或被截断），实时展示可解码区域"
            ),
            detail_en: format!(
                "IDAT stream broke at row {rec} / {total} (reordered or truncated) — showing partial decode"
            ),
            is_error: true,
            chunk_type: Some(ChunkType::IDAT),
        });
    }

    apply_preview_options(
        &mut raw.image,
        options,
        scan.gamma,
        scan.bkgd_rgb,
        raw.palette_indices.as_deref(),
    );

    Ok(DecodeOutput {
        image: raw.image,
        native_samples: raw.native_samples,
        ihdr: scan.ihdr,
        raw_scanline_filters: raw.raw_scanline_filters,
        palette_indices: raw.palette_indices,
        palette_rgb: scan.palette_rgb,
        trns_raw: scan.trns_raw,
        gamma: scan.gamma,
        bkgd_rgb: scan.bkgd_rgb,
        phys: scan.phys,
        has_srgb: scan.has_srgb,
        has_iccp: scan.has_iccp,
        warnings: scan.warnings,
        order_notes: scan.order_notes,
        partial_rows,
    })
}

/// Fast stride-sampling RGBA downscaler for smooth 60fps mid-drag previews on large images.
pub fn downscale_rgba_fast(buf: &RgbaImageBuffer, max_dim: u32) -> RgbaImageBuffer {
    if max_dim == 0
        || (buf.width <= max_dim && buf.height <= max_dim)
        || buf.width == 0
        || buf.height == 0
    {
        return buf.clone();
    }
    let scale = (max_dim as f64) / (buf.width.max(buf.height) as f64);
    let new_w = ((buf.width as f64 * scale).round() as u32).max(1);
    let new_h = ((buf.height as f64 * scale).round() as u32).max(1);
    let mut out = RgbaImageBuffer::new_transparent(new_w, new_h);
    let src_w = buf.width as usize;
    let dst_w = new_w as usize;
    let dst_h = new_h as usize;

    for dy in 0..dst_h {
        let sy = ((dy as u64) * (buf.height as u64) / (new_h as u64)) as usize;
        let src_row = sy * src_w;
        let dst_row = dy * dst_w;
        for dx in 0..dst_w {
            let sx = ((dx as u64) * (buf.width as u64) / (new_w as u64)) as usize;
            let s_off = (src_row + sx) * 4;
            let d_off = (dst_row + dx) * 4;
            out.pixels[d_off..d_off + 4].copy_from_slice(&buf.pixels[s_off..s_off + 4]);
        }
    }
    out
}

/// Fast 60fps mid-drag preview decoder; skips zlib re-decompression when `cached_base` matches
/// pixel-bearing chunks (`IHDR`, active `IDAT`, `PLTE`, `tRNS`) and optionally downscales huge
/// buffers (`> 1.5M` pixels) to `max_preview_dim` before post-processing.
pub fn decode_document_fast_preview(
    doc: &PngDocument,
    options: &PreviewOptions,
    cached_base: Option<(&PngDocument, &DecodeOutput)>,
    max_preview_dim: u32,
) -> Result<DecodeOutput, CoreError> {
    let mut scan = scan_document_stream(doc, options)?;
    let pixel_count = (scan.ihdr.width as u64).saturating_mul(scan.ihdr.height as u64);
    let should_downscale = max_preview_dim > 0
        && pixel_count > 1_500_000
        && (scan.ihdr.width > max_preview_dim || scan.ihdr.height > max_preview_dim);

    // 0ms zlib Fast Path when cached_base has identical active pixel-bearing chunks
    if let Some((base_doc, base_out)) = cached_base {
        if base_out.partial_rows.is_none()
            && base_out.ihdr == scan.ihdr
            && base_out.image.width == scan.ihdr.width
            && base_out.image.height == scan.ihdr.height
        {
            if let Ok(base_scan) = scan_document_stream(base_doc, &PreviewOptions::default()) {
                let cur_eff_trns = if options.apply_trns {
                    scan.trns_raw.as_deref()
                } else {
                    None
                };
                let same_pixels = slices_equal_concat(&base_scan.idat_slices, &scan.idat_slices)
                    && base_scan.palette_rgb == scan.palette_rgb
                    && base_scan.used_grayscale_fallback == scan.used_grayscale_fallback
                    && base_scan.trns_raw.as_deref() == cur_eff_trns;

                if same_pixels {
                    let exact_reuse = base_out.gamma == scan.gamma
                        && options.apply_gamma
                        && options.override_gamma.is_none()
                        && !options.apply_bkgd
                        && options.override_bkgd.is_none()
                        && options.channel == ChannelView::Rgba
                        && options.highlight_palette_index.is_none()
                        && !options.highlight_transparent;

                    if exact_reuse {
                        let (image, native_samples, palette_indices) = if should_downscale {
                            let img = downscale_rgba_fast(&base_out.image, max_preview_dim);
                            let ns = base_out
                                .native_samples
                                .as_ref()
                                .map(|b| downscale_native_samples_fast(b, img.width, img.height));
                            let idx = base_out.palette_indices.as_deref().map(|pi| {
                                downscale_palette_indices_fast(
                                    pi,
                                    base_out.image.width,
                                    base_out.image.height,
                                    img.width,
                                    img.height,
                                )
                            });
                            (img, ns, idx)
                        } else {
                            (
                                base_out.image.clone(),
                                base_out.native_samples.clone(),
                                base_out.palette_indices.clone(),
                            )
                        };
                        return Ok(DecodeOutput {
                            image,
                            native_samples,
                            ihdr: scan.ihdr,
                            raw_scanline_filters: base_out.raw_scanline_filters.clone(),
                            palette_indices,
                            palette_rgb: scan.palette_rgb,
                            trns_raw: scan.trns_raw,
                            gamma: scan.gamma,
                            bkgd_rgb: scan.bkgd_rgb,
                            phys: scan.phys,
                            has_srgb: scan.has_srgb,
                            has_iccp: scan.has_iccp,
                            warnings: scan.warnings,
                            order_notes: scan.order_notes,
                            partial_rows: None,
                        });
                    }

                    if is_identity_gamma(base_out.gamma) {
                        let (mut image, native_samples, palette_indices) = if should_downscale {
                            let img = downscale_rgba_fast(&base_out.image, max_preview_dim);
                            let ns = base_out
                                .native_samples
                                .as_ref()
                                .map(|b| downscale_native_samples_fast(b, img.width, img.height));
                            let idx = base_out.palette_indices.as_deref().map(|pi| {
                                downscale_palette_indices_fast(
                                    pi,
                                    base_out.image.width,
                                    base_out.image.height,
                                    img.width,
                                    img.height,
                                )
                            });
                            (img, ns, idx)
                        } else {
                            (
                                base_out.image.clone(),
                                base_out.native_samples.clone(),
                                base_out.palette_indices.clone(),
                            )
                        };
                        apply_preview_options(
                            &mut image,
                            options,
                            scan.gamma,
                            scan.bkgd_rgb,
                            palette_indices.as_deref(),
                        );
                        return Ok(DecodeOutput {
                            image,
                            native_samples,
                            ihdr: scan.ihdr,
                            raw_scanline_filters: base_out.raw_scanline_filters.clone(),
                            palette_indices,
                            palette_rgb: scan.palette_rgb,
                            trns_raw: scan.trns_raw,
                            gamma: scan.gamma,
                            bkgd_rgb: scan.bkgd_rgb,
                            phys: scan.phys,
                            has_srgb: scan.has_srgb,
                            has_iccp: scan.has_iccp,
                            warnings: scan.warnings,
                            order_notes: scan.order_notes,
                            partial_rows: None,
                        });
                    }
                }
            }
        }
    }

    // Full decode path (still downscaling large outputs BEFORE preview post-processing!)
    let idat_bytes = concat_idat_slices(&scan.idat_slices);
    let active_palette = scan
        .palette_rgb
        .as_deref()
        .or(scan.fallback_palette.as_deref());

    let outcome = decode_idat_stream_internal(
        &scan.ihdr,
        &idat_bytes,
        active_palette,
        scan.trns_raw.as_deref(),
        options.apply_trns,
        PartialDecodeMode::DiagnosticOverlay,
    )?;
    let mut raw = outcome.raw;
    let partial_rows = outcome.partial_rows;
    scan.warnings.append(&mut raw.warnings);

    if let Some((rec, total)) = partial_rows {
        scan.order_notes.push(OrderEffectNote {
            title_zh: format!("像素流在第 {rec} / {total} 行中断"),
            title_en: format!("IDAT stream broke at row {rec} / {total}"),
            detail_zh: format!(
                "像素流在第 {rec} / {total} 行中断（IDAT 乱序或被截断），实时展示可解码区域"
            ),
            detail_en: format!(
                "IDAT stream broke at row {rec} / {total} (reordered or truncated) — showing partial decode"
            ),
            is_error: true,
            chunk_type: Some(ChunkType::IDAT),
        });
    }

    if should_downscale {
        let orig_w = raw.image.width;
        let orig_h = raw.image.height;
        raw.image = downscale_rgba_fast(&raw.image, max_preview_dim);
        raw.native_samples = raw
            .native_samples
            .as_ref()
            .map(|b| downscale_native_samples_fast(b, raw.image.width, raw.image.height));
        raw.palette_indices = raw.palette_indices.as_deref().map(|pi| {
            downscale_palette_indices_fast(pi, orig_w, orig_h, raw.image.width, raw.image.height)
        });
    }

    apply_preview_options(
        &mut raw.image,
        options,
        scan.gamma,
        scan.bkgd_rgb,
        raw.palette_indices.as_deref(),
    );

    Ok(DecodeOutput {
        image: raw.image,
        native_samples: raw.native_samples,
        ihdr: scan.ihdr,
        raw_scanline_filters: raw.raw_scanline_filters,
        palette_indices: raw.palette_indices,
        palette_rgb: scan.palette_rgb,
        trns_raw: scan.trns_raw,
        gamma: scan.gamma,
        bkgd_rgb: scan.bkgd_rgb,
        phys: scan.phys,
        has_srgb: scan.has_srgb,
        has_iccp: scan.has_iccp,
        warnings: scan.warnings,
        order_notes: scan.order_notes,
        partial_rows,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PartialDecodeMode {
    ZeroPad,
    DiagnosticOverlay,
    PreserveTruncated,
}

pub(crate) struct StreamDecodeOutcome {
    pub raw: RawDecodedImage,
    pub partial_rows: Option<(u32, u32)>,
    pub valid_rows: Option<u32>,
    pub decoded_pixel_mask: Option<Vec<bool>>,
    pub truncated: bool,
}

/// Decompresses, unfilters, and converts a zlib-compressed PNG scanline stream (from `IDAT` or
/// APNG `fdAT`) into an `RgbaImageBuffer` along with native-depth samples, per-row filter bytes,
/// and optional palette indices.
pub fn decode_idat_stream(
    ihdr: &IhdrInfo,
    compressed_idat: &[u8],
    palette_rgb: Option<&[[u8; 3]]>,
    trns_raw: Option<&[u8]>,
    apply_trns: bool,
) -> Result<RawDecodedImage, CoreError> {
    let outcome = decode_idat_stream_internal(
        ihdr,
        compressed_idat,
        palette_rgb,
        trns_raw,
        apply_trns,
        PartialDecodeMode::ZeroPad,
    )?;
    Ok(outcome.raw)
}

/// APNG-aware stream decoder that preserves truncation diagnostics without zero-padding missing
/// scanlines or painting diagnostic overlay stripes.
pub(crate) fn decode_idat_stream_for_apng(
    ihdr: &IhdrInfo,
    compressed_idat: &[u8],
    palette_rgb: Option<&[[u8; 3]]>,
    trns_raw: Option<&[u8]>,
    apply_trns: bool,
) -> Result<StreamDecodeOutcome, CoreError> {
    decode_idat_stream_internal(
        ihdr,
        compressed_idat,
        palette_rgb,
        trns_raw,
        apply_trns,
        PartialDecodeMode::PreserveTruncated,
    )
}

fn fill_partial_missing_rows_pattern(image: &mut RgbaImageBuffer, start_row: u32) {
    for y in start_row..image.height {
        for x in 0..image.width {
            let px = if y == start_row {
                // Crisp 1px coral cut-off line marking where the IDAT stream broke
                [239, 108, 92, 215]
            } else if ((x / 6) + (y / 6)).is_multiple_of(2) {
                [38, 42, 52, 130]
            } else {
                [26, 29, 36, 68]
            };
            image.set_pixel(x, y, px);
        }
    }
}

fn decode_idat_stream_internal(
    ihdr: &IhdrInfo,
    compressed_idat: &[u8],
    palette_rgb: Option<&[[u8; 3]]>,
    trns_raw: Option<&[u8]>,
    apply_trns: bool,
    mode: PartialDecodeMode,
) -> Result<StreamDecodeOutcome, CoreError> {
    let pixel_count = validate_ihdr_for_decode(ihdr)?;
    let expected_raw_len = expected_decompressed_size(ihdr)?;

    // Stream-decompress in 4KB chunks using low-level `Decompress` so every valid byte inflated
    // right up to a mid-stream zlib error (e.g. swapped IDAT chunks) is preserved.
    let mut decompressed = Vec::with_capacity(expected_raw_len.min(16 * 1024 * 1024));
    let cap_len = expected_raw_len.saturating_add(1);
    let mut decomp = Decompress::new(true);
    let mut in_pos = 0usize;
    let mut out_buf = [0u8; 4096];
    let mut stream_err: Option<String> = None;

    while decompressed.len() < cap_len {
        let before_in = decomp.total_in();
        let before_out = decomp.total_out();
        let status = decomp.decompress(
            &compressed_idat[in_pos..],
            &mut out_buf,
            FlushDecompress::None,
        );
        let consumed = (decomp.total_in() - before_in) as usize;
        let produced = (decomp.total_out() - before_out) as usize;
        in_pos = in_pos.saturating_add(consumed);
        if produced > 0 {
            let take = produced.min(cap_len - decompressed.len());
            decompressed.extend_from_slice(&out_buf[..take]);
        }
        match status {
            Ok(Status::StreamEnd) => break,
            Ok(Status::Ok) | Ok(Status::BufError) => {
                if consumed == 0 && produced == 0 {
                    break;
                }
            }
            Err(err) => {
                stream_err = Some(err.to_string());
                break;
            }
        }
    }

    let mut warnings = Vec::new();
    if let Some(ref err) = stream_err {
        if decompressed.is_empty() {
            return Err(CoreError::DecompressionFailed(err.clone()));
        }
        warnings.push(format!(
            "Zlib stream ended early ({err}); displaying partial decoded scanlines."
        ));
    }

    let mut partial_rows: Option<(u32, u32)> = None;
    let mut valid_rows: Option<u32> = None;
    let mut truncated = false;
    let actual_decompressed_len = decompressed.len();

    if actual_decompressed_len > expected_raw_len {
        warnings.push(format!(
            "Decompressed scanline stream exceeded expected size ({expected_raw_len} bytes); extra bytes ignored."
        ));
        decompressed.truncate(expected_raw_len);
    } else if actual_decompressed_len < expected_raw_len && mode == PartialDecodeMode::ZeroPad {
        warnings.push(format!(
            "Decompressed scanline data shorter than expected ({actual_decompressed_len} < {expected_raw_len}); zero-padding remainder."
        ));
        decompressed.resize(expected_raw_len, 0);
    }

    let mut image = RgbaImageBuffer::new_transparent(ihdr.width, ihdr.height);
    let mut native_samples =
        NativeSampleBuffer::new_zeroed(ihdr.width, ihdr.height, ihdr.color_type, ihdr.bit_depth);
    let mut palette_indices = if ihdr.color_type == ColorType::Indexed {
        Some(vec![0u8; pixel_count as usize])
    } else {
        None
    };

    let bpp = ihdr.filter_bpp();
    let trns_gray = parse_trns_gray(trns_raw);
    let trns_rgb = parse_trns_rgb(trns_raw);
    let mut raw_scanline_filters = Vec::new();
    let mut palette_oob_warned = false;
    let mut cursor = 0usize;
    let mut decoded_pixel_mask: Option<Vec<bool>> = None;

    if !ihdr.is_interlaced() {
        let stride = ihdr.scanline_byte_len(ihdr.width);
        let row_bytes = stride + 1;
        let rows_to_decode = if mode != PartialDecodeMode::ZeroPad
            && actual_decompressed_len < expected_raw_len
        {
            let recovered = (actual_decompressed_len / row_bytes).min(ihdr.height as usize) as u32;
            if recovered == 0 {
                return Err(CoreError::DecompressionFailed(stream_err.unwrap_or_else(
                    || {
                        format!(
                            "IDAT stream truncated before first complete scanline ({actual_decompressed_len} < {row_bytes} bytes)"
                        )
                    },
                )));
            }
            if recovered < ihdr.height {
                truncated = true;
                valid_rows = Some(recovered);
                partial_rows = Some((recovered, ihdr.height));
                warnings.push(format!(
                    "Decompressed {recovered} / {} scanlines ({actual_decompressed_len} / {expected_raw_len} bytes).",
                    ihdr.height
                ));
            }
            recovered
        } else {
            ihdr.height
        };

        raw_scanline_filters.reserve(rows_to_decode as usize);
        let mut prev_row = vec![0u8; stride];
        let mut curr_row = vec![0u8; stride];

        for y in 0..rows_to_decode {
            let filter = decompressed[cursor];
            cursor += 1;
            raw_scanline_filters.push(filter);

            let src = &decompressed[cursor..cursor + stride];
            cursor += stride;

            unfilter_scanline(
                filter,
                src,
                &prev_row,
                &mut curr_row,
                bpp,
                y as usize,
                &mut warnings,
            );

            unpack_scanline_into_image(
                ihdr,
                &curr_row,
                ihdr.width,
                0,
                1,
                y,
                palette_rgb,
                trns_raw,
                trns_gray,
                trns_rgb,
                apply_trns,
                &mut image,
                &mut native_samples,
                palette_indices.as_deref_mut(),
                None,
                &mut palette_oob_warned,
                &mut warnings,
            );

            std::mem::swap(&mut prev_row, &mut curr_row);
        }

        if mode == PartialDecodeMode::DiagnosticOverlay {
            if let Some((recovered, _)) = partial_rows {
                fill_partial_missing_rows_pattern(&mut image, recovered);
            }
        }
    } else {
        // Adam7 7-pass interlacing
        let is_truncated = mode != PartialDecodeMode::ZeroPad && actual_decompressed_len < expected_raw_len;
        if is_truncated && mode == PartialDecodeMode::PreserveTruncated {
            decoded_pixel_mask = Some(vec![false; pixel_count as usize]);
        }
        let mut total_pass_rows = 0u32;
        let mut decoded_pass_rows = 0u32;
        let mut stopped_early = false;

        for pass in 0..7 {
            let x_start = ADAM7_X_START[pass];
            let x_step = ADAM7_X_STEP[pass];
            let y_start = ADAM7_Y_START[pass];
            let y_step = ADAM7_Y_STEP[pass];

            if ihdr.width <= x_start || ihdr.height <= y_start {
                continue;
            }
            let pass_w = (ihdr.width - x_start).div_ceil(x_step);
            let pass_h = (ihdr.height - y_start).div_ceil(y_step);
            total_pass_rows = total_pass_rows.saturating_add(pass_h);
            let stride = ihdr.scanline_byte_len(pass_w);
            let row_bytes = stride + 1;

            if stopped_early {
                continue;
            }

            let mut prev_row = vec![0u8; stride];
            let mut curr_row = vec![0u8; stride];

            for py in 0..pass_h {
                if cursor + row_bytes > decompressed.len() {
                    stopped_early = true;
                    break;
                }
                let filter = decompressed[cursor];
                cursor += 1;
                raw_scanline_filters.push(filter);

                let src = &decompressed[cursor..cursor + stride];
                cursor += stride;

                let row_idx = raw_scanline_filters.len() - 1;
                unfilter_scanline(
                    filter,
                    src,
                    &prev_row,
                    &mut curr_row,
                    bpp,
                    row_idx,
                    &mut warnings,
                );

                let dest_y = y_start + py * y_step;
                unpack_scanline_into_image(
                    ihdr,
                    &curr_row,
                    pass_w,
                    x_start,
                    x_step,
                    dest_y,
                    palette_rgb,
                    trns_raw,
                    trns_gray,
                    trns_rgb,
                    apply_trns,
                    &mut image,
                    &mut native_samples,
                    palette_indices.as_deref_mut(),
                    decoded_pixel_mask.as_deref_mut(),
                    &mut palette_oob_warned,
                    &mut warnings,
                );

                decoded_pass_rows = decoded_pass_rows.saturating_add(1);
                std::mem::swap(&mut prev_row, &mut curr_row);
            }
        }

        if is_truncated && stopped_early {
            if decoded_pass_rows == 0 {
                return Err(CoreError::DecompressionFailed(stream_err.unwrap_or_else(
                    || "Interlaced IDAT stream truncated before first complete scanline".to_string(),
                )));
            }
            truncated = true;
            let est_rows = ((decoded_pass_rows as u64 * ihdr.height as u64)
                / (total_pass_rows.max(1) as u64))
                .max(1)
                .min(ihdr.height.saturating_sub(1) as u64) as u32;
            partial_rows = Some((est_rows, ihdr.height));
            warnings.push(format!(
                "Interlaced IDAT stream ended early ({decoded_pass_rows} / {total_pass_rows} pass scanlines decoded)."
            ));
        }
    }

    Ok(StreamDecodeOutcome {
        raw: RawDecodedImage {
            image,
            native_samples: Some(native_samples),
            raw_scanline_filters,
            palette_indices,
            warnings,
        },
        partial_rows,
        valid_rows,
        decoded_pixel_mask,
        truncated,
    })
}

fn expected_decompressed_size(ihdr: &IhdrInfo) -> Result<usize, CoreError> {
    let total = if !ihdr.is_interlaced() {
        let stride = ihdr.scanline_byte_len(ihdr.width);
        let row_bytes = stride.checked_add(1).ok_or(CoreError::ImageTooLarge {
            width: ihdr.width,
            height: ihdr.height,
        })?;
        (ihdr.height as usize)
            .checked_mul(row_bytes)
            .ok_or(CoreError::ImageTooLarge {
                width: ihdr.width,
                height: ihdr.height,
            })?
    } else {
        let mut sum = 0usize;
        for pass in 0..7 {
            if ihdr.width <= ADAM7_X_START[pass] || ihdr.height <= ADAM7_Y_START[pass] {
                continue;
            }
            let pass_w = (ihdr.width - ADAM7_X_START[pass]).div_ceil(ADAM7_X_STEP[pass]);
            let pass_h = (ihdr.height - ADAM7_Y_START[pass]).div_ceil(ADAM7_Y_STEP[pass]);
            let stride = ihdr.scanline_byte_len(pass_w);
            let row_bytes = stride.checked_add(1).ok_or(CoreError::ImageTooLarge {
                width: ihdr.width,
                height: ihdr.height,
            })?;
            let pass_bytes = (pass_h as usize)
                .checked_mul(row_bytes)
                .ok_or(CoreError::ImageTooLarge {
                    width: ihdr.width,
                    height: ihdr.height,
                })?;
            sum = sum.checked_add(pass_bytes).ok_or(CoreError::ImageTooLarge {
                width: ihdr.width,
                height: ihdr.height,
            })?;
        }
        sum
    };

    if total > MAX_DECODE_RAW_BYTES {
        return Err(CoreError::ImageTooLarge {
            width: ihdr.width,
            height: ihdr.height,
        });
    }
    Ok(total)
}

fn unfilter_scanline(
    filter: u8,
    src: &[u8],
    prev: &[u8],
    dst: &mut [u8],
    bpp: usize,
    row_index: usize,
    warnings: &mut Vec<String>,
) {
    match filter {
        0 => dst.copy_from_slice(src),
        1 => {
            for i in 0..src.len() {
                let left = if i >= bpp { dst[i - bpp] } else { 0 };
                dst[i] = src[i].wrapping_add(left);
            }
        }
        2 => {
            for i in 0..src.len() {
                dst[i] = src[i].wrapping_add(prev[i]);
            }
        }
        3 => {
            for i in 0..src.len() {
                let left = if i >= bpp { dst[i - bpp] as u16 } else { 0 };
                let up = prev[i] as u16;
                let avg = ((left + up) >> 1) as u8;
                dst[i] = src[i].wrapping_add(avg);
            }
        }
        4 => {
            for i in 0..src.len() {
                let left = if i >= bpp { dst[i - bpp] } else { 0 };
                let up = prev[i];
                let up_left = if i >= bpp { prev[i - bpp] } else { 0 };
                dst[i] = src[i].wrapping_add(paeth_predictor(left, up, up_left));
            }
        }
        other => {
            if warnings.len() < 16 {
                warnings.push(format!(
                    "Invalid PNG filter type {other} on scanline {row_index}; falling back to None."
                ));
            }
            dst.copy_from_slice(src);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn unpack_scanline_into_image(
    ihdr: &IhdrInfo,
    row: &[u8],
    pixel_width: u32,
    x_start: u32,
    x_step: u32,
    dest_y: u32,
    palette_rgb: Option<&[[u8; 3]]>,
    trns_raw: Option<&[u8]>,
    trns_gray: Option<u16>,
    trns_rgb: Option<(u16, u16, u16)>,
    apply_trns: bool,
    image: &mut RgbaImageBuffer,
    native_samples: &mut NativeSampleBuffer,
    mut palette_indices: Option<&mut [u8]>,
    mut decoded_pixel_mask: Option<&mut [bool]>,
    palette_oob_warned: &mut bool,
    warnings: &mut Vec<String>,
) {
    let img_w = image.width as usize;
    let row_pixel_base = (dest_y as usize) * img_w;

    match (ihdr.color_type, ihdr.bit_depth) {
        (ColorType::Grayscale, 1 | 2 | 4) => {
            let depth = ihdr.bit_depth as usize;
            let mask = (1u8 << depth) - 1;
            let scale = match depth {
                1 => 255u8,
                2 => 85u8,
                4 => 17u8,
                _ => 1u8,
            };
            let per_byte = 8 / depth;
            for px in 0..pixel_width as usize {
                let byte = row[px / per_byte];
                let shift = 8 - depth * (1 + (px % per_byte));
                let sample = (byte >> shift) & mask;
                let g = sample * scale;
                let alpha = if apply_trns && trns_gray == Some(sample as u16) {
                    0
                } else {
                    255
                };
                let dest_x = (x_start as usize) + px * (x_step as usize);
                let pixel_idx = row_pixel_base + dest_x;
                native_samples.samples[pixel_idx] = sample as u16;
                if let Some(ref mut mask_buf) = decoded_pixel_mask {
                    mask_buf[pixel_idx] = true;
                }
                let out_idx = pixel_idx * 4;
                image.pixels[out_idx..out_idx + 4].copy_from_slice(&[g, g, g, alpha]);
            }
        }
        (ColorType::Grayscale, 8) => {
            for (px, &g) in row.iter().enumerate().take(pixel_width as usize) {
                let alpha = if apply_trns && trns_gray == Some(g as u16) {
                    0
                } else {
                    255
                };
                let dest_x = (x_start as usize) + px * (x_step as usize);
                let pixel_idx = row_pixel_base + dest_x;
                native_samples.samples[pixel_idx] = g as u16;
                if let Some(ref mut mask_buf) = decoded_pixel_mask {
                    mask_buf[pixel_idx] = true;
                }
                let out_idx = pixel_idx * 4;
                image.pixels[out_idx..out_idx + 4].copy_from_slice(&[g, g, g, alpha]);
            }
        }
        (ColorType::Grayscale, 16) => {
            for px in 0..pixel_width as usize {
                let v16 = u16::from_be_bytes([row[px * 2], row[px * 2 + 1]]);
                let g = (v16 >> 8) as u8;
                let alpha = if apply_trns && trns_gray == Some(v16) {
                    0
                } else {
                    255
                };
                let dest_x = (x_start as usize) + px * (x_step as usize);
                let pixel_idx = row_pixel_base + dest_x;
                native_samples.samples[pixel_idx] = v16;
                if let Some(ref mut mask_buf) = decoded_pixel_mask {
                    mask_buf[pixel_idx] = true;
                }
                let out_idx = pixel_idx * 4;
                image.pixels[out_idx..out_idx + 4].copy_from_slice(&[g, g, g, alpha]);
            }
        }
        (ColorType::Rgb, 8) => {
            for px in 0..pixel_width as usize {
                let r = row[px * 3];
                let g = row[px * 3 + 1];
                let b = row[px * 3 + 2];
                let alpha = if apply_trns && trns_rgb == Some((r as u16, g as u16, b as u16)) {
                    0
                } else {
                    255
                };
                let dest_x = (x_start as usize) + px * (x_step as usize);
                let pixel_idx = row_pixel_base + dest_x;
                let n_off = pixel_idx * 3;
                native_samples.samples[n_off] = r as u16;
                native_samples.samples[n_off + 1] = g as u16;
                native_samples.samples[n_off + 2] = b as u16;
                if let Some(ref mut mask_buf) = decoded_pixel_mask {
                    mask_buf[pixel_idx] = true;
                }
                let out_idx = pixel_idx * 4;
                image.pixels[out_idx..out_idx + 4].copy_from_slice(&[r, g, b, alpha]);
            }
        }
        (ColorType::Rgb, 16) => {
            for px in 0..pixel_width as usize {
                let off = px * 6;
                let r16 = u16::from_be_bytes([row[off], row[off + 1]]);
                let g16 = u16::from_be_bytes([row[off + 2], row[off + 3]]);
                let b16 = u16::from_be_bytes([row[off + 4], row[off + 5]]);
                let alpha = if apply_trns && trns_rgb == Some((r16, g16, b16)) {
                    0
                } else {
                    255
                };
                let dest_x = (x_start as usize) + px * (x_step as usize);
                let pixel_idx = row_pixel_base + dest_x;
                let n_off = pixel_idx * 3;
                native_samples.samples[n_off] = r16;
                native_samples.samples[n_off + 1] = g16;
                native_samples.samples[n_off + 2] = b16;
                if let Some(ref mut mask_buf) = decoded_pixel_mask {
                    mask_buf[pixel_idx] = true;
                }
                let out_idx = pixel_idx * 4;
                image.pixels[out_idx..out_idx + 4].copy_from_slice(&[
                    (r16 >> 8) as u8,
                    (g16 >> 8) as u8,
                    (b16 >> 8) as u8,
                    alpha,
                ]);
            }
        }
        (ColorType::Indexed, 1 | 2 | 4 | 8) => {
            let depth = ihdr.bit_depth as usize;
            let mask = if depth == 8 { 0xFFu8 } else { (1u8 << depth) - 1 };
            let per_byte = 8 / depth;
            let pal = palette_rgb.unwrap_or(&[]);
            for px in 0..pixel_width as usize {
                let idx = if depth == 8 {
                    row[px]
                } else {
                    let byte = row[px / per_byte];
                    let shift = 8 - depth * (1 + (px % per_byte));
                    (byte >> shift) & mask
                };
                let rgb = match pal.get(idx as usize) {
                    Some(&c) => c,
                    None => {
                        if !*palette_oob_warned {
                            *palette_oob_warned = true;
                            warnings.push(format!(
                                "Indexed pixel referenced out-of-range palette index {idx} (PLTE has {} entries).",
                                pal.len()
                            ));
                        }
                        [255, 0, 255]
                    }
                };
                let alpha = if apply_trns {
                    trns_raw
                        .and_then(|t| t.get(idx as usize).copied())
                        .unwrap_or(255)
                } else {
                    255
                };
                let dest_x = (x_start as usize) + px * (x_step as usize);
                let pixel_idx = row_pixel_base + dest_x;
                native_samples.samples[pixel_idx] = idx as u16;
                if let Some(ref mut indices) = palette_indices {
                    indices[pixel_idx] = idx;
                }
                if let Some(ref mut mask_buf) = decoded_pixel_mask {
                    mask_buf[pixel_idx] = true;
                }
                let out_idx = pixel_idx * 4;
                image.pixels[out_idx..out_idx + 4]
                    .copy_from_slice(&[rgb[0], rgb[1], rgb[2], alpha]);
            }
        }
        (ColorType::GrayscaleAlpha, 8) => {
            for px in 0..pixel_width as usize {
                let g = row[px * 2];
                let a = row[px * 2 + 1];
                let dest_x = (x_start as usize) + px * (x_step as usize);
                let pixel_idx = row_pixel_base + dest_x;
                let n_off = pixel_idx * 2;
                native_samples.samples[n_off] = g as u16;
                native_samples.samples[n_off + 1] = a as u16;
                if let Some(ref mut mask_buf) = decoded_pixel_mask {
                    mask_buf[pixel_idx] = true;
                }
                let out_idx = pixel_idx * 4;
                image.pixels[out_idx..out_idx + 4].copy_from_slice(&[g, g, g, a]);
            }
        }
        (ColorType::GrayscaleAlpha, 16) => {
            for px in 0..pixel_width as usize {
                let g16 = u16::from_be_bytes([row[px * 4], row[px * 4 + 1]]);
                let a16 = u16::from_be_bytes([row[px * 4 + 2], row[px * 4 + 3]]);
                let g = (g16 >> 8) as u8;
                let a = (a16 >> 8) as u8;
                let dest_x = (x_start as usize) + px * (x_step as usize);
                let pixel_idx = row_pixel_base + dest_x;
                let n_off = pixel_idx * 2;
                native_samples.samples[n_off] = g16;
                native_samples.samples[n_off + 1] = a16;
                if let Some(ref mut mask_buf) = decoded_pixel_mask {
                    mask_buf[pixel_idx] = true;
                }
                let out_idx = pixel_idx * 4;
                image.pixels[out_idx..out_idx + 4].copy_from_slice(&[g, g, g, a]);
            }
        }
        (ColorType::Rgba, 8) => {
            for px in 0..pixel_width as usize {
                let off = px * 4;
                let dest_x = (x_start as usize) + px * (x_step as usize);
                let pixel_idx = row_pixel_base + dest_x;
                let n_off = pixel_idx * 4;
                native_samples.samples[n_off] = row[off] as u16;
                native_samples.samples[n_off + 1] = row[off + 1] as u16;
                native_samples.samples[n_off + 2] = row[off + 2] as u16;
                native_samples.samples[n_off + 3] = row[off + 3] as u16;
                if let Some(ref mut mask_buf) = decoded_pixel_mask {
                    mask_buf[pixel_idx] = true;
                }
                let out_idx = pixel_idx * 4;
                image.pixels[out_idx..out_idx + 4].copy_from_slice(&row[off..off + 4]);
            }
        }
        (ColorType::Rgba, 16) => {
            for px in 0..pixel_width as usize {
                let off = px * 8;
                let r16 = u16::from_be_bytes([row[off], row[off + 1]]);
                let g16 = u16::from_be_bytes([row[off + 2], row[off + 3]]);
                let b16 = u16::from_be_bytes([row[off + 4], row[off + 5]]);
                let a16 = u16::from_be_bytes([row[off + 6], row[off + 7]]);
                let dest_x = (x_start as usize) + px * (x_step as usize);
                let pixel_idx = row_pixel_base + dest_x;
                let n_off = pixel_idx * 4;
                native_samples.samples[n_off] = r16;
                native_samples.samples[n_off + 1] = g16;
                native_samples.samples[n_off + 2] = b16;
                native_samples.samples[n_off + 3] = a16;
                if let Some(ref mut mask_buf) = decoded_pixel_mask {
                    mask_buf[pixel_idx] = true;
                }
                let out_idx = pixel_idx * 4;
                image.pixels[out_idx..out_idx + 4].copy_from_slice(&[
                    (r16 >> 8) as u8,
                    (g16 >> 8) as u8,
                    (b16 >> 8) as u8,
                    (a16 >> 8) as u8,
                ]);
            }
        }
        _ => {}
    }
}

fn parse_trns_gray(trns: Option<&[u8]>) -> Option<u16> {
    let data = trns?;
    if data.len() >= 2 {
        Some(u16::from_be_bytes([data[0], data[1]]))
    } else {
        None
    }
}

fn parse_trns_rgb(trns: Option<&[u8]>) -> Option<(u16, u16, u16)> {
    let data = trns?;
    if data.len() >= 6 {
        Some((
            u16::from_be_bytes([data[0], data[1]]),
            u16::from_be_bytes([data[2], data[3]]),
            u16::from_be_bytes([data[4], data[5]]),
        ))
    } else {
        None
    }
}

fn scale_sample_to_u8(val: u16, bit_depth: u8) -> u8 {
    match bit_depth {
        1 => (val.min(1) * 255) as u8,
        2 => (val.min(3) * 85) as u8,
        4 => (val.min(15) * 17) as u8,
        8 => (val & 0xFF) as u8,
        16 => (val >> 8) as u8,
        _ => (val & 0xFF) as u8,
    }
}

pub(crate) fn parse_bkgd(ihdr: &IhdrInfo, data: &[u8], palette_rgb: Option<&[[u8; 3]]>) -> Option<[u8; 3]> {
    match ihdr.color_type {
        ColorType::Indexed => {
            let idx = *data.first()? as usize;
            palette_rgb?.get(idx).copied()
        }
        ColorType::Grayscale | ColorType::GrayscaleAlpha => {
            if data.len() < 2 {
                return None;
            }
            let v = u16::from_be_bytes([data[0], data[1]]);
            let g = scale_sample_to_u8(v, ihdr.bit_depth);
            Some([g, g, g])
        }
        ColorType::Rgb | ColorType::Rgba => {
            if data.len() < 6 {
                return None;
            }
            let r = scale_sample_to_u8(u16::from_be_bytes([data[0], data[1]]), ihdr.bit_depth);
            let g = scale_sample_to_u8(u16::from_be_bytes([data[2], data[3]]), ihdr.bit_depth);
            let b = scale_sample_to_u8(u16::from_be_bytes([data[4], data[5]]), ihdr.bit_depth);
            Some([r, g, b])
        }
    }
}

pub(crate) fn apply_preview_options(
    image: &mut RgbaImageBuffer,
    options: &PreviewOptions,
    file_gamma: Option<f32>,
    file_bkgd: Option<[u8; 3]>,
    palette_indices: Option<&[u8]>,
) {
    // 1. Gamma curve shift (standard sRGB viewing gamma = 2.2 => file gamma 1/2.2 = 0.45455 is identity)
    let active_gamma = if let Some(g) = options.override_gamma {
        if g > 0.0 && g.is_finite() {
            Some(g)
        } else {
            None
        }
    } else if options.apply_gamma {
        file_gamma.filter(|&g| g > 0.0 && g.is_finite())
    } else {
        None
    };

    if let Some(g) = active_gamma {
        let exponent = 1.0f32 / (g * 2.2f32);
        if (exponent - 1.0).abs() > 1e-3 {
            let mut lut = [0u8; 256];
            for (i, slot) in lut.iter_mut().enumerate() {
                let norm = i as f32 / 255.0;
                let mapped = norm.powf(exponent).clamp(0.0, 1.0);
                *slot = (mapped * 255.0 + 0.5) as u8;
            }
            for px in image.pixels.chunks_exact_mut(4) {
                px[0] = lut[px[0] as usize];
                px[1] = lut[px[1] as usize];
                px[2] = lut[px[2] as usize];
            }
        }
    }

    // 2. bKGD / custom background matte compositing
    let bkgd_matte = options
        .override_bkgd
        .or(if options.apply_bkgd { file_bkgd } else { None });
    if let Some(bg) = bkgd_matte {
        for px in image.pixels.chunks_exact_mut(4) {
            let a = px[3] as u32;
            let inv = 255 - a;
            px[0] = ((px[0] as u32 * a + bg[0] as u32 * inv + 127) / 255) as u8;
            px[1] = ((px[1] as u32 * a + bg[1] as u32 * inv + 127) / 255) as u8;
            px[2] = ((px[2] as u32 * a + bg[2] as u32 * inv + 127) / 255) as u8;
            px[3] = 255;
        }
    }

    // 3. Highlight specific palette index (dims non-matching pixels and outlines matching region)
    if let (Some(target), Some(indices)) = (options.highlight_palette_index, palette_indices) {
        let w = image.width as usize;
        let h = image.height as usize;
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let px_off = i * 4;
                if indices[i] == target {
                    // Check if on boundary of matching region for crisp highlight outline
                    let is_edge = (x > 0 && indices[i - 1] != target)
                        || (x + 1 < w && indices[i + 1] != target)
                        || (y > 0 && indices[i - w] != target)
                        || (y + 1 < h && indices[i + w] != target);
                    if is_edge {
                        // Crisp bright coral-cyan outline accent blended with original color
                        image.pixels[px_off] = ((image.pixels[px_off] as u16 + 255) / 2) as u8;
                        image.pixels[px_off + 1] = ((image.pixels[px_off + 1] as u16 + 96) / 2) as u8;
                        image.pixels[px_off + 2] = ((image.pixels[px_off + 2] as u16 + 140) / 2) as u8;
                        image.pixels[px_off + 3] = 255;
                    } else if image.pixels[px_off + 3] < 96 {
                        // Make transparent matching palette entries visibly tinted so user can locate them
                        image.pixels[px_off] = 255;
                        image.pixels[px_off + 1] = 104;
                        image.pixels[px_off + 2] = 148;
                        image.pixels[px_off + 3] = 210;
                    }
                } else {
                    // Dim and slightly desaturate non-matching pixels
                    let r = image.pixels[px_off] as u32;
                    let g = image.pixels[px_off + 1] as u32;
                    let b = image.pixels[px_off + 2] as u32;
                    let luma = (r * 77 + g * 150 + b * 29) >> 8;
                    image.pixels[px_off] = ((luma * 2 + r) / 10) as u8;
                    image.pixels[px_off + 1] = ((luma * 2 + g) / 10) as u8;
                    image.pixels[px_off + 2] = ((luma * 2 + b) / 10) as u8;
                }
            }
        }
    }

    // 4. Highlight transparent / semi-transparent pixels
    if options.highlight_transparent {
        let w = image.width as usize;
        for (i, px) in image.pixels.chunks_exact_mut(4).enumerate() {
            let a = px[3];
            if a == 0 {
                let x = i % w;
                let y = i / w;
                let checker = ((x / 6) + (y / 6)).is_multiple_of(2);
                if checker {
                    px.copy_from_slice(&[255, 92, 138, 185]);
                } else {
                    px.copy_from_slice(&[255, 148, 178, 135]);
                }
            } else if a < 255 {
                // Blend bright teal/cyan indicator proportional to transparency
                let t = (255 - a) as u32;
                px[0] = ((px[0] as u32 * (255 - t) + 32 * t) / 255) as u8;
                px[1] = ((px[1] as u32 * (255 - t) + 216 * t) / 255) as u8;
                px[2] = ((px[2] as u32 * (255 - t) + 235 * t) / 255) as u8;
                px[3] = 255;
            }
        }
    }

    // 5. Channel isolation / matte view
    match options.channel {
        ChannelView::Rgba => {}
        ChannelView::Red => {
            for px in image.pixels.chunks_exact_mut(4) {
                let v = px[0];
                px.copy_from_slice(&[v, v, v, 255]);
            }
        }
        ChannelView::Green => {
            for px in image.pixels.chunks_exact_mut(4) {
                let v = px[1];
                px.copy_from_slice(&[v, v, v, 255]);
            }
        }
        ChannelView::Blue => {
            for px in image.pixels.chunks_exact_mut(4) {
                let v = px[2];
                px.copy_from_slice(&[v, v, v, 255]);
            }
        }
        ChannelView::Alpha => {
            for px in image.pixels.chunks_exact_mut(4) {
                let v = px[3];
                px.copy_from_slice(&[v, v, v, 255]);
            }
        }
        ChannelView::Matte(bg) => {
            for px in image.pixels.chunks_exact_mut(4) {
                let a = px[3] as u32;
                let inv = 255 - a;
                px[0] = ((px[0] as u32 * a + bg[0] as u32 * inv + 127) / 255) as u8;
                px[1] = ((px[1] as u32 * a + bg[1] as u32 * inv + 127) / 255) as u8;
                px[2] = ((px[2] as u32 * a + bg[2] as u32 * inv + 127) / 255) as u8;
                px[3] = 255;
            }
        }
    }
}

/// Renders a visual difference heatmap comparing two RGBA images.
/// Identical pixels are rendered as a dimmed dark reference, while even a 1-unit delta
/// is highlighted with a cyan -> gold -> coral-red intensity ramp.
pub fn render_diff_heatmap(a: &RgbaImageBuffer, b: &RgbaImageBuffer) -> RgbaImageBuffer {
    let w = a.width.max(b.width);
    let h = a.height.max(b.height);
    let mut out = RgbaImageBuffer::new_transparent(w, h);

    for y in 0..h {
        for x in 0..w {
            let pa = a.get_pixel(x, y);
            let pb = b.get_pixel(x, y);
            let color = match (pa, pb) {
                (Some(ca), Some(cb)) => {
                    let dr = ca[0].abs_diff(cb[0]) as u32;
                    let dg = ca[1].abs_diff(cb[1]) as u32;
                    let db = ca[2].abs_diff(cb[2]) as u32;
                    let da = ca[3].abs_diff(cb[3]) as u32;
                    let max_d = dr.max(dg).max(db).max(da);
                    if max_d == 0 {
                        let luma = ((ca[0] as u32 * 77 + ca[1] as u32 * 150 + ca[2] as u32 * 29) >> 8) as u8;
                        let dim = (luma / 4).saturating_add(14);
                        [dim, dim, dim.saturating_add(6), 255]
                    } else if max_d <= 8 {
                        // Subtle delta (e.g. LSB steganography) -> bright electric cyan
                        let t = (max_d * 255 / 8) as u8;
                        [40, 210u8.saturating_add(t / 6), 255, 255]
                    } else if max_d <= 64 {
                        // Moderate delta -> warm amber/gold
                        let t = ((max_d - 8) * 255 / 56) as u8;
                        [255, 220u8.saturating_sub(t / 3), 64u8.saturating_sub(t / 5), 255]
                    } else {
                        // Large delta -> vivid coral red
                        [255, 58, 92, 255]
                    }
                }
                _ => [255, 0, 180, 255], // Dimension mismatch region
            };
            out.set_pixel(x, y, color);
        }
    }

    out
}

/// Renders a split-curtain side-by-side comparison of `left` and `right` (`split_ratio` in `0.0..=1.0`).
pub fn render_side_by_side_preview(
    left: &RgbaImageBuffer,
    right: &RgbaImageBuffer,
    split_ratio: f32,
) -> RgbaImageBuffer {
    let w = left.width.max(right.width);
    let h = left.height.max(right.height);
    let mut out = RgbaImageBuffer::new_transparent(w, h);
    let clamped = split_ratio.clamp(0.0, 1.0);
    let split_x = ((w as f32) * clamped).round() as u32;

    for y in 0..h {
        for x in 0..w {
            let px = if w > 2 && x.abs_diff(split_x) <= 1 {
                [255, 252, 246, 255]
            } else if x < split_x {
                left.get_pixel(x, y).unwrap_or([24, 24, 28, 255])
            } else {
                right.get_pixel(x, y).unwrap_or([24, 24, 28, 255])
            };
            out.set_pixel(x, y, px);
        }
    }
    out
}

/// Inspects a single pixel in a `DecodeOutput`, returning RGBA values, native-depth channel
/// samples, optional palette index, and the raw scanline filter byte used for that row
/// (for non-interlaced PNGs).
pub fn inspect_pixel(decoded: &DecodeOutput, x: u32, y: u32) -> Option<PixelInspectorSample> {
    let rgba = decoded.image.get_pixel(x, y)?;
    let palette_index = decoded.palette_indices.as_ref().and_then(|indices| {
        let idx = (y as usize) * (decoded.image.width as usize) + (x as usize);
        indices.get(idx).copied()
    });
    let scanline_filter = if !decoded.ihdr.is_interlaced() {
        decoded.raw_scanline_filters.get(y as usize).copied()
    } else {
        None
    };
    let native_channels = decoded
        .native_samples
        .as_ref()
        .and_then(|ns| ns.pixel_samples(x, y).map(|s| s.to_vec()))
        .unwrap_or_else(|| rgba.iter().map(|&c| c as u16).collect());
    Some(PixelInspectorSample {
        x,
        y,
        rgba,
        palette_index,
        scanline_filter,
        bit_depth: decoded.ihdr.bit_depth,
        color_type: decoded.ihdr.color_type,
        native_channels,
    })
}

/// Filters and zlib-compresses raw scanline rows into a single `IDAT` (or APNG `fdAT` payload) byte stream.
pub fn encode_scanlines_to_idat(
    ihdr: &IhdrInfo,
    raw_rows: &[Vec<u8>],
    compression_level: u32,
    strategy: &FilterStrategy,
) -> Result<Vec<u8>, CoreError> {
    if !ihdr.color_type.is_valid_bit_depth(ihdr.bit_depth) {
        return Err(CoreError::InvalidIhdr(format!(
            "Unsupported bit depth {} for color type {:?}",
            ihdr.bit_depth, ihdr.color_type
        )));
    }
    let stride = ihdr.scanline_byte_len(ihdr.width);
    let bpp = ihdr.filter_bpp();
    if raw_rows.len() != ihdr.height as usize {
        return Err(CoreError::InvalidScanlineLength {
            expected: ihdr.height as usize,
            actual: raw_rows.len(),
        });
    }

    let mut filtered = Vec::with_capacity(raw_rows.len() * (1 + stride));
    let zero_prev = vec![0u8; stride];
    let mut scratch = vec![0u8; stride];
    let mut best_buf = vec![0u8; stride];

    for (y, row) in raw_rows.iter().enumerate() {
        if row.len() != stride {
            return Err(CoreError::InvalidScanlineLength {
                expected: stride,
                actual: row.len(),
            });
        }
        let prev: &[u8] = if y == 0 { &zero_prev } else { &raw_rows[y - 1] };

        match strategy {
            FilterStrategy::Fixed(f) => {
                let f = (*f).min(4);
                apply_filter(f, row, prev, bpp, &mut scratch);
                filtered.push(f);
                filtered.extend_from_slice(&scratch);
            }
            FilterStrategy::PerRow(filters) => {
                let f = filters.get(y).copied().unwrap_or(0).min(4);
                apply_filter(f, row, prev, bpp, &mut scratch);
                filtered.push(f);
                filtered.extend_from_slice(&scratch);
            }
            FilterStrategy::AdaptiveMinSum => {
                let mut best_filter = 0u8;
                let mut best_score = usize::MAX;
                for f in 0u8..=4 {
                    apply_filter(f, row, prev, bpp, &mut scratch);
                    let score: usize = scratch.iter().map(|&b| (b as i8).unsigned_abs() as usize).sum();
                    if score < best_score {
                        best_score = score;
                        best_filter = f;
                        best_buf.copy_from_slice(&scratch);
                    }
                }
                filtered.push(best_filter);
                filtered.extend_from_slice(&best_buf);
            }
        }
    }

    let level = Compression::new(compression_level.min(9));
    let mut encoder = ZlibEncoder::new(Vec::new(), level);
    encoder
        .write_all(&filtered)
        .map_err(|e| CoreError::CompressionFailed(e.to_string()))?;
    encoder
        .finish()
        .map_err(|e| CoreError::CompressionFailed(e.to_string()))
}

fn apply_filter(filter: u8, row: &[u8], prev: &[u8], bpp: usize, out: &mut [u8]) {
    match filter {
        0 => out.copy_from_slice(row),
        1 => {
            for i in 0..row.len() {
                let left = if i >= bpp { row[i - bpp] } else { 0 };
                out[i] = row[i].wrapping_sub(left);
            }
        }
        2 => {
            for i in 0..row.len() {
                out[i] = row[i].wrapping_sub(prev[i]);
            }
        }
        3 => {
            for i in 0..row.len() {
                let left = if i >= bpp { row[i - bpp] as u16 } else { 0 };
                let up = prev[i] as u16;
                let avg = ((left + up) >> 1) as u8;
                out[i] = row[i].wrapping_sub(avg);
            }
        }
        4 => {
            for i in 0..row.len() {
                let left = if i >= bpp { row[i - bpp] } else { 0 };
                let up = prev[i];
                let up_left = if i >= bpp { prev[i - bpp] } else { 0 };
                out[i] = row[i].wrapping_sub(paeth_predictor(left, up, up_left));
            }
        }
        _ => out.copy_from_slice(row),
    }
}

/// Encodes an RGBA8 pixel buffer into standard PNG chunks (`IHDR`, `IDAT`, `IEND`).
pub fn encode_rgba_to_png_chunks(
    width: u32,
    height: u32,
    rgba_pixels: &[u8],
    compression_level: u32,
    forced_filter: Option<u8>,
) -> Result<Vec<(ChunkType, Vec<u8>)>, CoreError> {
    let expected = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);
    if rgba_pixels.len() != expected {
        return Err(CoreError::InvalidChunkData(format!(
            "RGBA pixel buffer length mismatch: expected {expected}, got {}",
            rgba_pixels.len()
        )));
    }
    let ihdr = IhdrInfo {
        width,
        height,
        bit_depth: 8,
        color_type: ColorType::Rgba,
        compression: 0,
        filter: 0,
        interlace: 0,
    };
    let stride = (width as usize) * 4;
    let rows: Vec<Vec<u8>> = (0..height as usize)
        .map(|y| rgba_pixels[y * stride..(y + 1) * stride].to_vec())
        .collect();
    let strategy = match forced_filter {
        Some(f) => FilterStrategy::Fixed(f),
        None => FilterStrategy::AdaptiveMinSum,
    };
    let idat = encode_scanlines_to_idat(&ihdr, &rows, compression_level, &strategy)?;

    Ok(vec![
        (ChunkType::IHDR, ihdr.to_bytes().to_vec()),
        (ChunkType::IDAT, idat),
        (ChunkType::IEND, Vec::new()),
    ])
}

/// Convenience helper to construct a complete `PngDocument` from RGBA8 pixels.
pub fn build_png_document_from_rgba(
    width: u32,
    height: u32,
    rgba_pixels: &[u8],
    compression_level: u32,
    forced_filter: Option<u8>,
) -> Result<PngDocument, CoreError> {
    let chunks = encode_rgba_to_png_chunks(width, height, rgba_pixels, compression_level, forced_filter)?;
    let mut doc = PngDocument::new_empty();
    for (ct, data) in chunks {
        let idx = doc.chunks.len();
        doc.insert_chunk(idx, ct, data)?;
    }
    Ok(doc)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compress_raw(raw: &[u8]) -> Vec<u8> {
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(raw).unwrap();
        enc.finish().unwrap()
    }

    fn make_doc(
        ihdr: IhdrInfo,
        plte: Option<Vec<u8>>,
        trns: Option<Vec<u8>>,
        idat: Vec<u8>,
    ) -> PngDocument {
        let mut doc = PngDocument::new_empty();
        doc.insert_chunk(0, ChunkType::IHDR, ihdr.to_bytes().to_vec())
            .unwrap();
        if let Some(p) = plte {
            let idx = doc.chunks.len();
            doc.insert_chunk(idx, ChunkType::PLTE, p).unwrap();
        }
        if let Some(t) = trns {
            let idx = doc.chunks.len();
            doc.insert_chunk(idx, ChunkType::TRNS, t).unwrap();
        }
        let idx = doc.chunks.len();
        doc.insert_chunk(idx, ChunkType::IDAT, idat).unwrap();
        let idx = doc.chunks.len();
        doc.insert_chunk(idx, ChunkType::IEND, Vec::new()).unwrap();
        doc
    }

    #[test]
    fn native_samples_preserve_exact_1_2_4_16_bit_and_inspect_pixel() {
        // 1. 1-bit Grayscale
        let ihdr1 = IhdrInfo {
            width: 5,
            height: 1,
            bit_depth: 1,
            color_type: ColorType::Grayscale,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        // pixels: 1, 0, 1, 1, 0 -> 0b1011_0000 = 0xB0
        let idat1 = encode_scanlines_to_idat(&ihdr1, &[vec![0xB0]], 6, &FilterStrategy::Fixed(0))
            .unwrap();
        let dec1 = decode_document(&make_doc(ihdr1, None, None, idat1), &PreviewOptions::default())
            .unwrap();
        let ns1 = dec1.native_samples.as_ref().unwrap();
        assert_eq!(ns1.samples, vec![1, 0, 1, 1, 0]);
        let px1 = inspect_pixel(&dec1, 3, 0).unwrap();
        assert_eq!(px1.bit_depth, 1);
        assert_eq!(px1.color_type, ColorType::Grayscale);
        assert_eq!(px1.native_channels, vec![1]);

        // 2. 2-bit Indexed
        let ihdr2 = IhdrInfo {
            width: 4,
            height: 1,
            bit_depth: 2,
            color_type: ColorType::Indexed,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        // indices: 3, 2, 1, 0 -> 0b11_10_01_00 = 0xE4
        let idat2 = encode_scanlines_to_idat(&ihdr2, &[vec![0xE4]], 6, &FilterStrategy::Fixed(1))
            .unwrap();
        let plte2 = vec![10, 0, 0, 0, 20, 0, 0, 0, 30, 40, 50, 60];
        let dec2 = decode_document(
            &make_doc(ihdr2, Some(plte2), None, idat2),
            &PreviewOptions::default(),
        )
        .unwrap();
        let ns2 = dec2.native_samples.as_ref().unwrap();
        assert_eq!(ns2.samples, vec![3, 2, 1, 0]);
        let px2 = inspect_pixel(&dec2, 0, 0).unwrap();
        assert_eq!(px2.bit_depth, 2);
        assert_eq!(px2.color_type, ColorType::Indexed);
        assert_eq!(px2.palette_index, Some(3));
        assert_eq!(px2.native_channels, vec![3]);

        // 3. 4-bit Grayscale
        let ihdr4 = IhdrInfo {
            width: 3,
            height: 1,
            bit_depth: 4,
            color_type: ColorType::Grayscale,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        // samples: 11 (0xB), 4 (0x4), 15 (0xF) -> bytes [0xB4, 0xF0]
        let idat4 =
            encode_scanlines_to_idat(&ihdr4, &[vec![0xB4, 0xF0]], 6, &FilterStrategy::AdaptiveMinSum)
                .unwrap();
        let dec4 = decode_document(&make_doc(ihdr4, None, None, idat4), &PreviewOptions::default())
            .unwrap();
        let px4 = inspect_pixel(&dec4, 0, 0).unwrap();
        assert_eq!(px4.bit_depth, 4);
        assert_eq!(px4.native_channels, vec![11]);
        assert_eq!(inspect_pixel(&dec4, 2, 0).unwrap().native_channels, vec![15]);

        // 4. 16-bit RGBA — exact low-byte preservation!
        let ihdr16 = IhdrInfo {
            width: 2,
            height: 1,
            bit_depth: 16,
            color_type: ColorType::Rgba,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        let row16 = vec![
            0xFF, 0xFE, 0x80, 0x01, 0x00, 0x7B, 0xFF, 0xFF, // pixel 0: [65534, 32769, 123, 65535]
            0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0, // pixel 1
        ];
        let idat16 =
            encode_scanlines_to_idat(&ihdr16, &[row16], 6, &FilterStrategy::Fixed(4)).unwrap();
        let dec16 =
            decode_document(&make_doc(ihdr16, None, None, idat16), &PreviewOptions::default())
                .unwrap();
        let px16_0 = inspect_pixel(&dec16, 0, 0).unwrap();
        assert_eq!(px16_0.bit_depth, 16);
        assert_eq!(px16_0.color_type, ColorType::Rgba);
        assert_eq!(px16_0.rgba, [0xFF, 0x80, 0x00, 0xFF]);
        assert_eq!(px16_0.native_channels, vec![0xFFFE, 0x8001, 0x007B, 0xFFFF]);

        let px16_1 = inspect_pixel(&dec16, 1, 0).unwrap();
        assert_eq!(px16_1.native_channels, vec![0x1234, 0x5678, 0x9ABC, 0xDEF0]);
    }

    #[test]
    fn native_samples_preserve_exact_16bit_and_4bit_adam7_interlaced() {
        // 16-bit RGB Adam7 interlaced (9x7 non-multiple-of-8)
        let w = 9u32;
        let h = 7u32;
        let ihdr = IhdrInfo {
            width: w,
            height: h,
            bit_depth: 16,
            color_type: ColorType::Rgb,
            compression: 0,
            filter: 0,
            interlace: 1,
        };
        let sample_at = |x: u32, y: u32| -> [u16; 3] {
            [
                ((x * 777 + y * 131 + 17) & 0xFFFF) as u16,
                ((x * 521 + y * 997 + 43) & 0xFFFF) as u16,
                ((x * 1234 + y * 5678 + 99) & 0xFFFF) as u16,
            ]
        };

        let mut raw_stream = Vec::new();
        for pass in 0..7 {
            if w <= ADAM7_X_START[pass] || h <= ADAM7_Y_START[pass] {
                continue;
            }
            let pass_w = (w - ADAM7_X_START[pass]).div_ceil(ADAM7_X_STEP[pass]);
            let pass_h = (h - ADAM7_Y_START[pass]).div_ceil(ADAM7_Y_STEP[pass]);
            for py in 0..pass_h {
                raw_stream.push(0); // Filter None
                for px in 0..pass_w {
                    let x = ADAM7_X_START[pass] + px * ADAM7_X_STEP[pass];
                    let y = ADAM7_Y_START[pass] + py * ADAM7_Y_STEP[pass];
                    for ch in sample_at(x, y) {
                        raw_stream.extend_from_slice(&ch.to_be_bytes());
                    }
                }
            }
        }

        let doc = make_doc(ihdr, None, None, compress_raw(&raw_stream));
        let dec = decode_document(&doc, &PreviewOptions::default()).unwrap();
        let ns = dec.native_samples.as_ref().unwrap();
        assert_eq!(ns.bit_depth, 16);
        assert_eq!(ns.channels_per_pixel, 3);
        for y in 0..h {
            for x in 0..w {
                let expected = sample_at(x, y);
                assert_eq!(ns.pixel_samples(x, y), Some(&expected[..]));
                let px = inspect_pixel(&dec, x, y).unwrap();
                assert_eq!(px.native_channels, expected.to_vec());
            }
        }
    }
}
