use crate::decoder::{apply_preview_options, decode_idat_stream_for_apng, parse_bkgd};
use crate::optimize::refresh_chunk_crc;
use crate::types::{
    ChunkId, ChunkType, ColorType, CoreError, IhdrInfo, PngChunk, PngDocument, PreviewOptions,
    RgbaImageBuffer,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// APNG frame disposal operation (`fcTL` byte 24).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum ApngDisposeOp {
    None = 0,
    Background = 1,
    Previous = 2,
}

impl ApngDisposeOp {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::None),
            1 => Some(Self::Background),
            2 => Some(Self::Previous),
            _ => None,
        }
    }

    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Background => "Background",
            Self::Previous => "Previous",
        }
    }

    pub fn label_zh(self) -> &'static str {
        match self {
            Self::None => "保留 (None)",
            Self::Background => "清为透明 (Background)",
            Self::Previous => "恢复上帧 (Previous)",
        }
    }
}

/// APNG frame blend operation (`fcTL` byte 25).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum ApngBlendOp {
    Source = 0,
    Over = 1,
}

impl ApngBlendOp {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Source),
            1 => Some(Self::Over),
            _ => None,
        }
    }

    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::Source => "Source (Replace)",
            Self::Over => "Over (Alpha Blend)",
        }
    }

    pub fn label_zh(self) -> &'static str {
        match self {
            Self::Source => "直接覆盖 (Source)",
            Self::Over => "透明叠加 (Over)",
        }
    }
}

/// Parsed metadata and chunk ownership for a single APNG animation frame.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApngFrameInfo {
    pub frame_index: usize,
    pub fctl_chunk_id: ChunkId,
    pub sequence_number: u32,
    pub width: u32,
    pub height: u32,
    pub x_offset: u32,
    pub y_offset: u32,
    pub delay_num: u16,
    pub delay_den: u16,
    pub dispose_op: ApngDisposeOp,
    pub blend_op: ApngBlendOp,
    pub uses_idat: bool,
    pub data_chunk_ids: Vec<ChunkId>,
    pub payload_bytes: usize,
}

impl ApngFrameInfo {
    /// Returns the frame display duration in milliseconds per the APNG specification
    /// (a zero denominator is treated as 100, i.e. hundredths of a second).
    pub fn delay_ms(&self) -> u32 {
        if self.delay_num == 0 {
            return 0;
        }
        let den = if self.delay_den == 0 {
            100u64
        } else {
            self.delay_den as u64
        };
        let num = (self.delay_num as u64) * 1000;
        ((num + den / 2) / den) as u32
    }
}

/// Single composited APNG animation frame with timing and per-frame decode diagnostics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApngDecodedFrame {
    pub frame_index: usize,
    pub image: RgbaImageBuffer,
    pub delay_ms: u32,
    pub warnings: Vec<String>,
    pub truncated: bool,
}

/// Complete structural summary of an Animated PNG (`acTL` + `fcTL` + `IDAT`/`fdAT`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApngAnimation {
    pub num_frames: u32,
    pub num_plays: u32,
    pub default_image_is_frame_0: bool,
    pub frames: Vec<ApngFrameInfo>,
}

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

fn parse_fctl_chunk(
    chunk: &PngChunk,
    frame_index: usize,
    uses_idat: bool,
) -> Option<ApngFrameInfo> {
    let d = &chunk.data;
    if d.len() != 26 {
        return None;
    }
    let sequence_number = u32::from_be_bytes([d[0], d[1], d[2], d[3]]);
    let width = u32::from_be_bytes([d[4], d[5], d[6], d[7]]);
    let height = u32::from_be_bytes([d[8], d[9], d[10], d[11]]);
    let x_offset = u32::from_be_bytes([d[12], d[13], d[14], d[15]]);
    let y_offset = u32::from_be_bytes([d[16], d[17], d[18], d[19]]);
    let delay_num = u16::from_be_bytes([d[20], d[21]]);
    let delay_den = u16::from_be_bytes([d[22], d[23]]);
    let dispose_op = ApngDisposeOp::from_u8(d[24]).unwrap_or(ApngDisposeOp::None);
    let blend_op = ApngBlendOp::from_u8(d[25]).unwrap_or(ApngBlendOp::Source);

    Some(ApngFrameInfo {
        frame_index,
        fctl_chunk_id: chunk.id,
        sequence_number,
        width,
        height,
        x_offset,
        y_offset,
        delay_num,
        delay_den,
        dispose_op,
        blend_op,
        uses_idat,
        data_chunk_ids: Vec::new(),
        payload_bytes: 0,
    })
}

/// Parses APNG animation headers and frame chunk mappings from a `PngDocument`.
/// Returns `None` if the document is not an APNG (missing valid 8-byte `acTL`).
pub fn parse_apng_info(doc: &PngDocument) -> Option<ApngAnimation> {
    parse_apng_info_with_disabled(doc, &[])
}

fn parse_apng_info_with_disabled(
    doc: &PngDocument,
    disabled_chunk_ids: &[ChunkId],
) -> Option<ApngAnimation> {
    let actl = doc
        .chunks
        .iter()
        .find(|c| c.chunk_type == ChunkType::ACTL && !disabled_chunk_ids.contains(&c.id))?;
    if actl.data.len() != 8 {
        return None;
    }
    let num_frames = u32::from_be_bytes([actl.data[0], actl.data[1], actl.data[2], actl.data[3]]);
    let num_plays = u32::from_be_bytes([actl.data[4], actl.data[5], actl.data[6], actl.data[7]]);

    let first_idat_idx = doc
        .chunks
        .iter()
        .position(|c| c.chunk_type == ChunkType::IDAT);
    let first_valid_fctl_idx = doc.chunks.iter().position(|c| {
        c.chunk_type == ChunkType::FCTL
            && !disabled_chunk_ids.contains(&c.id)
            && c.data.len() == 26
    });

    let default_image_is_frame_0 = match (first_valid_fctl_idx, first_idat_idx) {
        (Some(fctl_i), Some(idat_i)) => fctl_i < idat_i,
        _ => false,
    };

    let mut frames: Vec<ApngFrameInfo> = Vec::new();
    let mut seen_idat = false;
    // Tracks whether the most recent fcTL was valid and active; if a malformed or muted fcTL
    // appears, we break frame ownership so subsequent fdAT chunks are NEVER merged into the
    // previous valid frame.
    let mut current_frame_valid = false;

    for chunk in &doc.chunks {
        let is_disabled = disabled_chunk_ids.contains(&chunk.id);
        match chunk.chunk_type {
            ChunkType::IEND => {
                if !is_disabled {
                    break;
                }
            }
            ChunkType::FCTL => {
                if is_disabled {
                    current_frame_valid = false;
                    continue;
                }
                let uses_idat = !seen_idat && default_image_is_frame_0 && frames.is_empty();
                let frame_idx = frames.len();
                if let Some(info) = parse_fctl_chunk(chunk, frame_idx, uses_idat) {
                    frames.push(info);
                    current_frame_valid = true;
                } else {
                    // Malformed fcTL (data.len() != 26): isolate following fdAT/IDAT chunks.
                    current_frame_valid = false;
                }
            }
            ChunkType::IDAT => {
                seen_idat = true;
                if !is_disabled && current_frame_valid {
                    if let Some(last) = frames.last_mut() {
                        if last.uses_idat {
                            last.data_chunk_ids.push(chunk.id);
                            last.payload_bytes += chunk.data.len();
                        }
                    }
                }
            }
            ChunkType::FDAT => {
                if !is_disabled && current_frame_valid {
                    if let Some(last) = frames.last_mut() {
                        if !last.uses_idat {
                            last.data_chunk_ids.push(chunk.id);
                            last.payload_bytes += chunk.data.len().saturating_sub(4);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    Some(ApngAnimation {
        num_frames,
        num_plays,
        default_image_is_frame_0,
        frames,
    })
}

// ---------------------------------------------------------------------------
// Full APNG Frame Compositor
// ---------------------------------------------------------------------------

#[inline]
fn blend_over(src: [u8; 4], dst: [u8; 4]) -> [u8; 4] {
    let sa = src[3];
    if sa == 255 {
        return src;
    }
    if sa == 0 {
        return dst;
    }
    let da = dst[3];
    if da == 0 {
        return src;
    }

    let sa_f = sa as f32 / 255.0;
    let da_f = da as f32 / 255.0;
    let out_a = sa_f + da_f * (1.0 - sa_f);
    if out_a <= 0.0 {
        return [0, 0, 0, 0];
    }

    let inv_sa = 1.0 - sa_f;
    let mix = |sc: u8, dc: u8| -> u8 {
        ((sc as f32 * sa_f + dc as f32 * da_f * inv_sa) / out_a)
            .round()
            .clamp(0.0, 255.0) as u8
    };

    [
        mix(src[0], dst[0]),
        mix(src[1], dst[1]),
        mix(src[2], dst[2]),
        (out_a * 255.0).round().clamp(0.0, 255.0) as u8,
    ]
}

#[inline]
fn blend_over_u16(src: [u16; 4], dst: [u16; 4]) -> [u16; 4] {
    let sa = src[3];
    if sa == u16::MAX {
        return src;
    }
    if sa == 0 {
        return dst;
    }
    let da = dst[3];
    if da == 0 {
        return src;
    }

    let sa_f = sa as f64 / 65535.0;
    let da_f = da as f64 / 65535.0;
    let inv_sa = 1.0 - sa_f;
    let out_a = sa_f + da_f * inv_sa;
    if out_a <= 0.0 {
        return [0, 0, 0, 0];
    }

    let mix = |sc: u16, dc: u16| -> u16 {
        ((sc as f64 * sa_f + dc as f64 * da_f * inv_sa) / out_a)
            .round()
            .clamp(0.0, 65535.0) as u16
    };

    [
        mix(src[0], dst[0]),
        mix(src[1], dst[1]),
        mix(src[2], dst[2]),
        (out_a * 65535.0).round().clamp(0.0, 65535.0) as u16,
    ]
}

fn clear_rect(canvas: &mut RgbaImageBuffer, x_off: u32, y_off: u32, width: u32, height: u32) {
    let cw = canvas.width;
    let ch = canvas.height;
    let x_end = x_off.saturating_add(width).min(cw);
    let y_end = y_off.saturating_add(height).min(ch);
    for y in y_off.min(ch)..y_end {
        for x in x_off.min(cw)..x_end {
            canvas.set_pixel(x, y, [0, 0, 0, 0]);
        }
    }
}

fn clear_rect_u16(
    canvas16: &mut [u16],
    cw: u32,
    ch: u32,
    x_off: u32,
    y_off: u32,
    width: u32,
    height: u32,
) {
    let x_end = x_off.saturating_add(width).min(cw);
    let y_end = y_off.saturating_add(height).min(ch);
    let cw_usize = cw as usize;
    for y in y_off.min(ch)..y_end {
        let row_base = (y as usize) * cw_usize;
        for x in x_off.min(cw)..x_end {
            let off = (row_base + (x as usize)) * 4;
            if off + 4 <= canvas16.len() {
                canvas16[off..off + 4].fill(0);
            }
        }
    }
}

fn canvas16_to_rgba8(canvas16: &[u16], width: u32, height: u32) -> RgbaImageBuffer {
    let mut pixels = Vec::with_capacity(canvas16.len());
    for &sample in canvas16 {
        pixels.push((sample >> 8) as u8);
    }
    RgbaImageBuffer {
        width,
        height,
        pixels,
    }
}

fn build_apng_grayscale_fallback_palette(bit_depth: u8) -> Vec<[u8; 3]> {
    let count = match bit_depth {
        1 => 2,
        2 => 4,
        4 => 16,
        _ => 256,
    };
    let mut pal = Vec::with_capacity(256);
    for i in 0..256usize {
        let v = if i < count {
            ((i * 255) / (count - 1).max(1)) as u8
        } else {
            i as u8
        };
        pal.push([v, v, v]);
    }
    pal
}

const MAX_APNG_CANVAS_PIXELS: u64 = 64_000_000;
const MAX_APNG_TOTAL_RGBA_BYTES: u64 = 512 * 1024 * 1024; // 512 MiB cap across all decoded frames

/// Decodes and composites every APNG frame over the `IHDR` canvas, applying `x_offset`,
/// `y_offset`, `ApngBlendOp` (`Source`/`Over`), `ApngDisposeOp` (`None`/`Background`/`Previous`),
/// exact 16-bit Porter-Duff compositing when `ihdr.bit_depth == 16`, and all `PreviewOptions`
/// (including `disabled_chunk_ids`, `apply_trns`, `gAMA`, `bKGD`, and channel views).
pub fn decode_apng_frames_with_options(
    doc: &PngDocument,
    opts: &PreviewOptions,
) -> Result<Vec<ApngDecodedFrame>, CoreError> {
    let ihdr_chunk = doc
        .chunks
        .iter()
        .find(|c| c.chunk_type == ChunkType::IHDR && !opts.disabled_chunk_ids.contains(&c.id))
        .ok_or(CoreError::MissingIhdr)?;
    let ihdr = IhdrInfo::from_bytes(&ihdr_chunk.data)?;

    if ihdr.width == 0 || ihdr.height == 0 {
        return Err(CoreError::InvalidIhdr(format!(
            "Dimensions must be non-zero, got {}x{}",
            ihdr.width, ihdr.height
        )));
    }
    let canvas_pixels = (ihdr.width as u64).saturating_mul(ihdr.height as u64);
    if canvas_pixels > MAX_APNG_CANVAS_PIXELS {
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

    let anim = parse_apng_info_with_disabled(doc, &opts.disabled_chunk_ids).ok_or_else(|| {
        CoreError::InvalidChunkData("Document does not contain a valid APNG acTL chunk".to_string())
    })?;

    if anim.frames.is_empty() {
        return Err(CoreError::InvalidChunkData(
            "APNG contains no valid fcTL frames".to_string(),
        ));
    }

    let total_rgba_bytes = canvas_pixels
        .saturating_mul(4)
        .saturating_mul(anim.frames.len() as u64);
    if total_rgba_bytes > MAX_APNG_TOTAL_RGBA_BYTES {
        return Err(CoreError::ImageTooLarge {
            width: ihdr.width,
            height: ihdr.height,
        });
    }

    // Collect pre-IDAT active ancillary chunks respecting chunk order and `disabled_chunk_ids`.
    let mut palette_rgb: Option<Vec<[u8; 3]>> = None;
    let mut plte_muted = false;
    let mut trns_raw: Option<Vec<u8>> = None;
    let mut file_gamma: Option<f32> = None;
    let mut file_bkgd: Option<[u8; 3]> = None;

    for chunk in &doc.chunks {
        let is_disabled = opts.disabled_chunk_ids.contains(&chunk.id);
        if is_disabled {
            if chunk.chunk_type == ChunkType::PLTE {
                plte_muted = true;
            }
            continue;
        }
        if matches!(chunk.chunk_type, ChunkType::IDAT | ChunkType::IEND) {
            break;
        }
        match chunk.chunk_type {
            ChunkType::PLTE => {
                if palette_rgb.is_none() {
                    palette_rgb = Some(
                        chunk
                            .data
                            .chunks_exact(3)
                            .map(|c| [c[0], c[1], c[2]])
                            .collect(),
                    );
                }
            }
            ChunkType::TRNS => {
                if trns_raw.is_none()
                    && (ihdr.color_type != ColorType::Indexed || palette_rgb.is_some())
                {
                    trns_raw = Some(chunk.data.clone());
                }
            }
            ChunkType::GAMA => {
                if file_gamma.is_none() && chunk.data.len() == 4 {
                    let raw = u32::from_be_bytes([
                        chunk.data[0],
                        chunk.data[1],
                        chunk.data[2],
                        chunk.data[3],
                    ]);
                    if raw > 0 {
                        file_gamma = Some(raw as f32 / 100_000.0);
                    }
                }
            }
            ChunkType::BKGD => {
                if file_bkgd.is_none()
                    && (ihdr.color_type != ColorType::Indexed || palette_rgb.is_some())
                {
                    file_bkgd = parse_bkgd(&ihdr, &chunk.data, palette_rgb.as_deref());
                }
            }
            _ => {}
        }
    }

    let fallback_palette = if ihdr.color_type == ColorType::Indexed
        && palette_rgb.as_ref().is_none_or(|p| p.is_empty())
    {
        if plte_muted {
            Some(build_apng_grayscale_fallback_palette(ihdr.bit_depth))
        } else {
            return Err(CoreError::MissingPlte);
        }
    } else {
        None
    };
    let active_palette = palette_rgb.as_deref().or(fallback_palette.as_deref());
    let active_trns = if opts.apply_trns {
        trns_raw.as_deref()
    } else {
        None
    };

    let use_16bit = ihdr.bit_depth == 16;
    let cw = ihdr.width;
    let ch = ihdr.height;
    let mut canvas8 = if use_16bit {
        RgbaImageBuffer::new_transparent(0, 0)
    } else {
        RgbaImageBuffer::new_transparent(cw, ch)
    };
    let mut canvas16: Vec<u16> = if use_16bit {
        vec![0u16; (cw as usize).saturating_mul(ch as usize).saturating_mul(4)]
    } else {
        Vec::new()
    };

    let mut output: Vec<ApngDecodedFrame> = Vec::with_capacity(anim.frames.len());

    let snapshot_display = |use_16: bool, c16: &[u16], c8: &RgbaImageBuffer| -> RgbaImageBuffer {
        let mut img = if use_16 {
            canvas16_to_rgba8(c16, cw, ch)
        } else {
            c8.clone()
        };
        apply_preview_options(&mut img, opts, file_gamma, file_bkgd, None);
        img
    };

    for (idx, frame) in anim.frames.iter().enumerate() {
        if (frame.width as u64).saturating_mul(frame.height as u64) > MAX_APNG_CANVAS_PIXELS {
            return Err(CoreError::ImageTooLarge {
                width: frame.width,
                height: frame.height,
            });
        }

        if frame.width == 0 || frame.height == 0 {
            output.push(ApngDecodedFrame {
                frame_index: frame.frame_index,
                image: snapshot_display(use_16bit, &canvas16, &canvas8),
                delay_ms: frame.delay_ms(),
                warnings: vec![format!(
                    "APNG frame {} has zero dimension ({}x{}); preserving previous canvas.",
                    frame.frame_index, frame.width, frame.height
                )],
                truncated: true,
            });
            continue;
        }

        // Assemble zlib stream from this frame's active IDAT or fdAT chunks
        let mut compressed = Vec::with_capacity(frame.payload_bytes);
        for &cid in &frame.data_chunk_ids {
            if let Some(chunk) = doc.chunk_by_id(cid) {
                if frame.uses_idat {
                    compressed.extend_from_slice(&chunk.data);
                } else if chunk.data.len() > 4 {
                    compressed.extend_from_slice(&chunk.data[4..]);
                }
            }
        }

        if compressed.is_empty() {
            output.push(ApngDecodedFrame {
                frame_index: frame.frame_index,
                image: snapshot_display(use_16bit, &canvas16, &canvas8),
                delay_ms: frame.delay_ms(),
                warnings: vec![format!(
                    "APNG frame {} has no active pixel data chunks; preserving previous canvas.",
                    frame.frame_index
                )],
                truncated: true,
            });
            continue;
        }

        let frame_ihdr = IhdrInfo {
            width: frame.width,
            height: frame.height,
            ..ihdr
        };
        let outcome = match decode_idat_stream_for_apng(
            &frame_ihdr,
            &compressed,
            active_palette,
            trns_raw.as_deref(),
            opts.apply_trns,
        ) {
            Ok(res) => res,
            Err(err) => {
                output.push(ApngDecodedFrame {
                    frame_index: frame.frame_index,
                    image: snapshot_display(use_16bit, &canvas16, &canvas8),
                    delay_ms: frame.delay_ms(),
                    warnings: vec![format!(
                        "APNG frame {} decode failed ({err}); preserving previous canvas.",
                        frame.frame_index
                    )],
                    truncated: true,
                });
                continue;
            }
        };

        // Per APNG spec: if frame 0 specifies DisposeOp::Previous, treat it as Background
        let effective_dispose = if idx == 0 && frame.dispose_op == ApngDisposeOp::Previous {
            ApngDisposeOp::Background
        } else {
            frame.dispose_op
        };

        let prev_snapshot8 = if !use_16bit && effective_dispose == ApngDisposeOp::Previous {
            Some(canvas8.clone())
        } else {
            None
        };
        let prev_snapshot16 = if use_16bit && effective_dispose == ApngDisposeOp::Previous {
            Some(canvas16.clone())
        } else {
            None
        };

        let sub_img = &outcome.raw.image;
        let sub_native = outcome.raw.native_samples.as_ref();
        let max_valid_y = outcome.valid_rows.unwrap_or(sub_img.height).min(sub_img.height);
        let pixel_mask = outcome.decoded_pixel_mask.as_deref();
        let sub_w_usize = sub_img.width as usize;
        let cw_usize = cw as usize;

        // Composite only validly decoded rows/pixels onto canvas (never overwrite canvas with
        // zero-padded rows when an fdAT stream was truncated!).
        for fy in 0..max_valid_y {
            let cy = frame.y_offset.saturating_add(fy);
            if cy >= ch {
                break;
            }
            for fx in 0..sub_img.width {
                let cx = frame.x_offset.saturating_add(fx);
                if cx >= cw {
                    break;
                }
                if let Some(mask) = pixel_mask {
                    let sub_idx = (fy as usize) * sub_w_usize + (fx as usize);
                    if !mask.get(sub_idx).copied().unwrap_or(false) {
                        continue;
                    }
                }
                if use_16bit {
                    let src16 = sub_native
                        .and_then(|ns| ns.rgba16_at(fx, fy, active_palette, active_trns))
                        .unwrap_or_else(|| {
                            let p = sub_img.get_pixel(fx, fy).unwrap_or([0, 0, 0, 0]);
                            [
                                (p[0] as u16) * 257,
                                (p[1] as u16) * 257,
                                (p[2] as u16) * 257,
                                (p[3] as u16) * 257,
                            ]
                        });
                    let off = ((cy as usize) * cw_usize + (cx as usize)) * 4;
                    let out16 = match frame.blend_op {
                        ApngBlendOp::Source => src16,
                        ApngBlendOp::Over => {
                            let dst16 = [
                                canvas16[off],
                                canvas16[off + 1],
                                canvas16[off + 2],
                                canvas16[off + 3],
                            ];
                            blend_over_u16(src16, dst16)
                        }
                    };
                    canvas16[off..off + 4].copy_from_slice(&out16);
                } else {
                    let src = sub_img.get_pixel(fx, fy).unwrap_or([0, 0, 0, 0]);
                    let out_px = match frame.blend_op {
                        ApngBlendOp::Source => src,
                        ApngBlendOp::Over => {
                            let dst = canvas8.get_pixel(cx, cy).unwrap_or([0, 0, 0, 0]);
                            blend_over(src, dst)
                        }
                    };
                    canvas8.set_pixel(cx, cy, out_px);
                }
            }
        }

        output.push(ApngDecodedFrame {
            frame_index: frame.frame_index,
            image: snapshot_display(use_16bit, &canvas16, &canvas8),
            delay_ms: frame.delay_ms(),
            warnings: outcome.raw.warnings,
            truncated: outcome.truncated,
        });

        // Apply disposal operation before rendering the next frame
        match effective_dispose {
            ApngDisposeOp::None => {}
            ApngDisposeOp::Background => {
                if use_16bit {
                    clear_rect_u16(
                        &mut canvas16,
                        cw,
                        ch,
                        frame.x_offset,
                        frame.y_offset,
                        frame.width,
                        frame.height,
                    );
                } else {
                    clear_rect(
                        &mut canvas8,
                        frame.x_offset,
                        frame.y_offset,
                        frame.width,
                        frame.height,
                    );
                }
            }
            ApngDisposeOp::Previous => {
                if use_16bit {
                    if let Some(prev) = prev_snapshot16 {
                        canvas16 = prev;
                    }
                } else if let Some(prev) = prev_snapshot8 {
                    canvas8 = prev;
                }
            }
        }
    }

    Ok(output)
}

/// Decodes and composites every APNG frame over the `IHDR` canvas, applying `x_offset`,
/// `y_offset`, `ApngBlendOp` (`Source`/`Over`), and `ApngDisposeOp` (`None`/`Background`/`Previous`).
///
/// Returns `Vec<(composited_rgba_frame, delay_ms)>`.
pub fn decode_apng_frames(doc: &PngDocument) -> Result<Vec<(RgbaImageBuffer, u32)>, CoreError> {
    let frames = decode_apng_frames_with_options(doc, &PreviewOptions::default())?;
    Ok(frames.into_iter().map(|f| (f.image, f.delay_ms)).collect())
}

// ---------------------------------------------------------------------------
// APNG Editing & Frame Reordering APIs
// ---------------------------------------------------------------------------

/// Updates `delay_num` and `delay_den` in the `fcTL` chunk of `frame_index` and recalculates CRC.
pub fn update_frame_delay(
    doc: &mut PngDocument,
    frame_index: usize,
    delay_num: u16,
    delay_den: u16,
) -> Result<(), CoreError> {
    let anim = parse_apng_info(doc).ok_or_else(|| {
        CoreError::InvalidChunkData("Document is not an APNG (missing acTL)".to_string())
    })?;
    let frame = anim.frames.get(frame_index).ok_or(CoreError::IndexOutOfBounds {
        index: frame_index,
        len: anim.frames.len(),
    })?;
    let fctl_id = frame.fctl_chunk_id;

    let chunk = doc
        .chunk_by_id_mut(fctl_id)
        .ok_or(CoreError::ChunkNotFound(fctl_id))?;
    if chunk.data.len() != 26 {
        return Err(CoreError::InvalidChunkData(format!(
            "fcTL chunk must be 26 bytes, got {}",
            chunk.data.len()
        )));
    }
    chunk.data[20..22].copy_from_slice(&delay_num.to_be_bytes());
    chunk.data[22..24].copy_from_slice(&delay_den.to_be_bytes());
    refresh_chunk_crc(chunk);
    Ok(())
}

/// Updates `dispose_op` and `blend_op` in the `fcTL` chunk of `frame_index` and recalculates CRC.
pub fn update_frame_ops(
    doc: &mut PngDocument,
    frame_index: usize,
    dispose_op: ApngDisposeOp,
    blend_op: ApngBlendOp,
) -> Result<(), CoreError> {
    let anim = parse_apng_info(doc).ok_or_else(|| {
        CoreError::InvalidChunkData("Document is not an APNG (missing acTL)".to_string())
    })?;
    let frame = anim.frames.get(frame_index).ok_or(CoreError::IndexOutOfBounds {
        index: frame_index,
        len: anim.frames.len(),
    })?;
    let fctl_id = frame.fctl_chunk_id;

    let chunk = doc
        .chunk_by_id_mut(fctl_id)
        .ok_or(CoreError::ChunkNotFound(fctl_id))?;
    if chunk.data.len() != 26 {
        return Err(CoreError::InvalidChunkData(format!(
            "fcTL chunk must be 26 bytes, got {}",
            chunk.data.len()
        )));
    }
    chunk.data[24] = dispose_op.as_u8();
    chunk.data[25] = blend_op.as_u8();
    refresh_chunk_crc(chunk);
    Ok(())
}

/// Updates `num_plays` (`0` = infinite loop) in the `acTL` chunk and recalculates CRC.
pub fn update_loop_count(doc: &mut PngDocument, num_plays: u32) -> Result<(), CoreError> {
    let actl = doc
        .chunks
        .iter_mut()
        .find(|c| c.chunk_type == ChunkType::ACTL)
        .ok_or_else(|| {
            CoreError::InvalidChunkData("Document does not contain an acTL chunk".to_string())
        })?;
    if actl.data.len() != 8 {
        return Err(CoreError::InvalidChunkData(format!(
            "acTL chunk must be 8 bytes, got {}",
            actl.data.len()
        )));
    }
    actl.data[4..8].copy_from_slice(&num_plays.to_be_bytes());
    refresh_chunk_crc(actl);
    Ok(())
}

struct ExtractedFrame {
    fctl_id: ChunkId,
    fctl_data: Vec<u8>,
    width: u32,
    height: u32,
    x_offset: u32,
    y_offset: u32,
    /// Raw zlib payload slices (with any 4-byte `fdAT` sequence prefix stripped), paired with ChunkId.
    payloads: Vec<(ChunkId, Vec<u8>)>,
}

/// Moves APNG frame `from_frame` to position `to_frame`, properly converting `IDAT` <-> `fdAT`
/// whenever frame 0 changes, stripping/prepending the 4-byte `fdAT` sequence prefix,
/// re-numbering ALL `fcTL`/`fdAT` `sequence_number`s sequentially `0, 1, 2, ...`,
/// and recalculating all affected chunk CRCs.
pub fn reorder_apng_frames(
    doc: &mut PngDocument,
    from_frame: usize,
    to_frame: usize,
) -> Result<(), CoreError> {
    let ihdr_chunk = doc
        .first_chunk(ChunkType::IHDR)
        .ok_or(CoreError::MissingIhdr)?;
    let ihdr = IhdrInfo::from_bytes(&ihdr_chunk.data)?;

    let anim = parse_apng_info(doc).ok_or_else(|| {
        CoreError::InvalidChunkData("Document is not an APNG (missing acTL)".to_string())
    })?;
    let frame_count = anim.frames.len();
    if from_frame >= frame_count {
        return Err(CoreError::IndexOutOfBounds {
            index: from_frame,
            len: frame_count,
        });
    }
    if to_frame >= frame_count {
        return Err(CoreError::IndexOutOfBounds {
            index: to_frame,
            len: frame_count,
        });
    }
    if from_frame == to_frame {
        return Ok(());
    }

    // Extract all frames and track all chunk IDs belonging to animation frames
    let mut extracted: Vec<ExtractedFrame> = Vec::with_capacity(frame_count);
    let mut removed_ids: HashSet<ChunkId> = HashSet::new();

    for frame in &anim.frames {
        let fctl = doc
            .chunk_by_id(frame.fctl_chunk_id)
            .ok_or(CoreError::ChunkNotFound(frame.fctl_chunk_id))?;
        removed_ids.insert(fctl.id);

        let mut payloads = Vec::with_capacity(frame.data_chunk_ids.len());
        for &cid in &frame.data_chunk_ids {
            let dc = doc
                .chunk_by_id(cid)
                .ok_or(CoreError::ChunkNotFound(cid))?;
            let raw = if frame.uses_idat {
                dc.data.clone()
            } else if dc.data.len() >= 4 {
                dc.data[4..].to_vec()
            } else {
                Vec::new()
            };
            payloads.push((cid, raw));
            removed_ids.insert(cid);
        }

        extracted.push(ExtractedFrame {
            fctl_id: fctl.id,
            fctl_data: fctl.data.clone(),
            width: frame.width,
            height: frame.height,
            x_offset: frame.x_offset,
            y_offset: frame.y_offset,
            payloads,
        });
    }

    // Perform the reorder
    let moved = extracted.remove(from_frame);
    extracted.insert(to_frame, moved);

    // Frame 0 can use IDAT only if default image was frame 0 AND new frame 0 matches full IHDR canvas
    let new_f0 = &extracted[0];
    let new_f0_full_canvas = new_f0.width == ihdr.width
        && new_f0.height == ihdr.height
        && new_f0.x_offset == 0
        && new_f0.y_offset == 0;
    let emit_frame0_as_idat = anim.default_image_is_frame_0 && new_f0_full_canvas;

    // If default image was frame 0, but the dragged sub-frame doesn't match canvas bounds,
    // preserve the original IDAT chunks as a static fallback image and emit all frames as fcTL+fdAT after IDAT.
    if anim.default_image_is_frame_0 && !emit_frame0_as_idat {
        for &cid in &anim.frames[0].data_chunk_ids {
            removed_ids.remove(&cid);
        }
        // Give new ChunkIds to any payload entries whose IDs stay on the fallback static IDAT
        for frame in &mut extracted {
            for (cid, _) in &mut frame.payloads {
                if !removed_ids.contains(cid) {
                    *cid = doc.alloc_chunk_id();
                }
            }
        }
    }

    // Find insertion anchor index in the surviving chunk list
    let mut surviving_before_anchor = 0usize;
    let mut anchor_found = false;
    if emit_frame0_as_idat {
        // Anchor at the first IDAT so any legal pre-IDAT chunks (PLTE, tRNS, bKGD, pHYs, etc.)
        // that lay between fcTL#0 and IDAT remain strictly BEFORE fcTL#0 + IDAT!
        for c in &doc.chunks {
            if c.chunk_type == ChunkType::IDAT {
                anchor_found = true;
                break;
            }
            if !removed_ids.contains(&c.id) {
                surviving_before_anchor += 1;
            }
        }
    } else {
        // Insert immediately after the last surviving IDAT chunk (or before IEND)
        let mut last_idat_pos = None;
        let mut idx = 0usize;
        for c in &doc.chunks {
            if !removed_ids.contains(&c.id) {
                if c.chunk_type == ChunkType::IDAT {
                    last_idat_pos = Some(idx);
                }
                idx += 1;
            }
        }
        if let Some(pos) = last_idat_pos {
            surviving_before_anchor = pos + 1;
            anchor_found = true;
        }
    }

    let mut remaining: Vec<PngChunk> = doc
        .chunks
        .drain(..)
        .filter(|c| !removed_ids.contains(&c.id))
        .collect();

    let insert_idx = if anchor_found {
        surviving_before_anchor.min(remaining.len())
    } else {
        remaining
            .iter()
            .position(|c| c.chunk_type == ChunkType::IEND)
            .unwrap_or(remaining.len())
    };

    // Rebuild all frame chunks with contiguous sequence numbers 0, 1, 2, ...
    let mut rebuilt_chunks: Vec<PngChunk> = Vec::new();
    let mut seq = 0u32;

    for (idx, frame) in extracted.into_iter().enumerate() {
        let mut fctl_data = frame.fctl_data;
        if fctl_data.len() >= 4 {
            fctl_data[0..4].copy_from_slice(&seq.to_be_bytes());
        }
        seq = seq.saturating_add(1);

        let mut fctl_chunk = PngChunk {
            id: frame.fctl_id,
            chunk_type: ChunkType::FCTL,
            data: fctl_data,
            crc: 0,
            crc_valid: true,
            original_offset: 0,
        };
        refresh_chunk_crc(&mut fctl_chunk);
        rebuilt_chunks.push(fctl_chunk);

        let use_idat = idx == 0 && emit_frame0_as_idat;
        for (cid, raw_payload) in frame.payloads {
            let mut data_chunk = if use_idat {
                PngChunk {
                    id: cid,
                    chunk_type: ChunkType::IDAT,
                    data: raw_payload,
                    crc: 0,
                    crc_valid: true,
                    original_offset: 0,
                }
            } else {
                let mut fdat_data = Vec::with_capacity(4 + raw_payload.len());
                fdat_data.extend_from_slice(&seq.to_be_bytes());
                fdat_data.extend_from_slice(&raw_payload);
                seq = seq.saturating_add(1);
                PngChunk {
                    id: cid,
                    chunk_type: ChunkType::FDAT,
                    data: fdat_data,
                    crc: 0,
                    crc_valid: true,
                    original_offset: 0,
                }
            };
            refresh_chunk_crc(&mut data_chunk);
            rebuilt_chunks.push(data_chunk);
        }
    }

    // Splice rebuilt frame chunks back in
    let tail = remaining.split_off(insert_idx);
    remaining.extend(rebuilt_chunks);
    remaining.extend(tail);
    doc.chunks = remaining;

    Ok(())
}

// ---------------------------------------------------------------------------
// APNG Forensics Suite (Header-Only, Zero Zlib Inflation)
// ---------------------------------------------------------------------------

/// An APNG animation frame whose display duration is a stark short outlier relative to the rest
/// of the animation (e.g., 1ms flash frames hiding flag pieces inside a 20ms animation).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApngOutlierFrame {
    pub frame_index: usize,
    pub delay_ms: u32,
    pub delay_num: u16,
    pub delay_den: u16,
}

/// Structural and steganographic forensic summary computed purely from APNG `fcTL` chunk headers
/// (no frame zlib decompression required, executing in `< 1 ms` even on 500+ frame APNGs).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApngForensicsReport {
    pub frame_count: usize,
    pub median_delay_ms: u32,
    pub outlier_flash_frames: Vec<ApngOutlierFrame>,
    pub decoded_delay_num_ascii: Option<String>,
    pub delay_binary_hint: Option<String>,
    pub has_varying_offsets: bool,
    pub offset_points: Vec<(u32, u32)>,
    pub offset_bounds: Option<(u32, u32, u32, u32)>,
}

impl ApngForensicsReport {
    /// Returns `true` if any forensic anomaly or hidden metadata channel was detected.
    pub fn has_any_finding(&self) -> bool {
        !self.outlier_flash_frames.is_empty()
            || self.decoded_delay_num_ascii.is_some()
            || self.delay_binary_hint.is_some()
            || self.has_varying_offsets
    }
}

fn gcd_u16(mut a: u16, mut b: u16) -> u16 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

fn canonical_delay_ratio(num: u16, den: u16) -> (u16, u16) {
    let eff_den = if den == 0 { 100 } else { den };
    if num == 0 {
        return (0, 1);
    }
    let g = gcd_u16(num, eff_den);
    (num / g, eff_den / g)
}

fn cmp_delay_ratio(a: (u16, u16), b: (u16, u16)) -> std::cmp::Ordering {
    let lhs = (a.0 as u64) * (b.1 as u64);
    let rhs = (b.0 as u64) * (a.1 as u64);
    lhs.cmp(&rhs)
}

fn contains_flag_marker(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    lower.contains("ctfshow{")
        || lower.contains("flag{")
        || lower.contains("ctf{")
        || lower.contains("ctfshow")
        || lower.contains("flag")
}

fn is_printable_ascii_byte(b: u8) -> bool {
    (0x20..=0x7E).contains(&b) || matches!(b, b'\n' | b'\r' | b'\t')
}

fn is_meaningful_ascii_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'{' | b'}' | b'_' | b'-')
}

fn try_decode_delay_text(values: &[u16]) -> Option<String> {
    if values.len() < 8 {
        return None;
    }

    let mut freqs: HashMap<u16, usize> = HashMap::new();
    for &v in values {
        *freqs.entry(v).or_insert(0) += 1;
    }
    // Reject constant or 2-3 value normal animations (e.g., uniform 90ms='Z' or 100ms='d')
    if freqs.len() < 4 {
        return None;
    }
    let max_freq = freqs.values().copied().max().unwrap_or(0);

    // Path 1: All values fit in u8 and form valid UTF-8 (handles ASCII and multibyte UTF-8 like CJK+flag)
    if values.iter().all(|&v| v <= 255) {
        let bytes: Vec<u8> = values.iter().map(|&v| v as u8).collect();
        let trimmed_len = bytes
            .iter()
            .rposition(|&b| b != 0)
            .map_or(0, |idx| idx + 1);
        if trimmed_len >= 4 {
            if let Ok(text) = std::str::from_utf8(&bytes[..trimmed_len]) {
                let mut total_chars = 0usize;
                let mut printable_chars = 0usize;
                let mut meaningful_chars = 0usize;
                for ch in text.chars() {
                    total_chars += 1;
                    if !ch.is_control() || matches!(ch, '\n' | '\r' | '\t') {
                        printable_chars += 1;
                    }
                    if ch.is_alphanumeric() || matches!(ch, '{' | '}' | '_' | '-' | ' ') {
                        meaningful_chars += 1;
                    }
                }
                let has_flag = contains_flag_marker(text);
                if total_chars >= 4
                    && printable_chars * 4 >= total_chars * 3
                    && (has_flag
                        || (meaningful_chars * 2 >= total_chars
                            && max_freq * 5 < values.len() * 4))
                {
                    return Some(text.to_string());
                }
            }
        }
    }

    // Path 2: Mixed/lossy printable ASCII extraction (e.g., a few outlier values > 255 mixed with ASCII)
    let mut printable_count = 0usize;
    let mut meaningful_count = 0usize;
    let mut extracted = String::new();
    for &v in values {
        if v <= 0x7E && is_printable_ascii_byte(v as u8) {
            let b = v as u8;
            printable_count += 1;
            if is_meaningful_ascii_byte(b) {
                meaningful_count += 1;
            }
            extracted.push(b as char);
        }
    }
    if extracted.len() < 8 {
        return None;
    }
    let has_flag = contains_flag_marker(&extracted);
    if has_flag
        || (printable_count * 4 >= values.len() * 3
            && meaningful_count * 2 >= printable_count
            && max_freq * 5 < values.len() * 4)
    {
        return Some(extracted);
    }

    None
}

fn decode_morse_token(token: &str) -> Option<char> {
    let ch = match token {
        ".-" => 'A',
        "-..." => 'B',
        "-.-." => 'C',
        "-.." => 'D',
        "." => 'E',
        "..-." => 'F',
        "--." => 'G',
        "...." => 'H',
        ".." => 'I',
        ".---" => 'J',
        "-.-" => 'K',
        ".-.." => 'L',
        "--" => 'M',
        "-." => 'N',
        "---" => 'O',
        ".--." => 'P',
        "--.-" => 'Q',
        ".-." => 'R',
        "..." => 'S',
        "-" => 'T',
        "..-" => 'U',
        "...-" => 'V',
        ".--" => 'W',
        "-..-" => 'X',
        "-.--" => 'Y',
        "--.." => 'Z',
        "-----" => '0',
        ".----" => '1',
        "..---" => '2',
        "...--" => '3',
        "....-" => '4',
        "....." => '5',
        "-...." => '6',
        "--..." => '7',
        "---.." => '8',
        "----." => '9',
        "..--.-" => '_',
        "-....-" => '-',
        _ => return None,
    };
    Some(ch)
}

fn try_decode_delay_binary_or_morse(frames: &[ApngFrameInfo]) -> Option<String> {
    let ratios: Vec<(u16, u16)> = frames
        .iter()
        .map(|f| canonical_delay_ratio(f.delay_num, f.delay_den))
        .collect();
    let mut distinct: Vec<(u16, u16)> = ratios
        .iter()
        .copied()
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    distinct.sort_by(|&a, &b| cmp_delay_ratio(a, b));

    // 2-value binary ASCII (MSB-first, both polarities)
    if distinct.len() == 2 && frames.len() >= 16 {
        let low = distinct[0];
        let high = distinct[1];

        let mut best: Option<(i32, String)> = None;
        let offsets: &[usize] = if frames.len() >= 17 { &[0, 1] } else { &[0] };

        for &start in offsets {
            if start > 0 && best.is_some() {
                break;
            }
            for &high_is_one in &[true, false] {
                let slice = &ratios[start..];
                let mut bytes: Vec<u8> = Vec::with_capacity(slice.len() / 8);
                for chunk in slice.chunks_exact(8) {
                    let mut byte = 0u8;
                    for &r in chunk {
                        let bit = if high_is_one {
                            u8::from(r == high)
                        } else {
                            u8::from(r == low)
                        };
                        byte = (byte << 1) | bit;
                    }
                    bytes.push(byte);
                }

                // Strip trailing NUL padding if present
                while bytes.last() == Some(&0) {
                    bytes.pop();
                }
                if bytes.len() < 2 {
                    continue;
                }
                if !bytes.iter().all(|&b| is_printable_ascii_byte(b)) {
                    continue;
                }

                // Reject trivial alternating delays like [10,20,10,20,...] -> "UUUU"
                let distinct_bytes: HashSet<u8> = bytes.iter().copied().collect();
                let min_distinct = if bytes.len() >= 4 { 3 } else { 2 };
                if distinct_bytes.len() < min_distinct {
                    continue;
                }

                let text = String::from_utf8(bytes.clone()).ok()?;
                let has_flag = contains_flag_marker(&text);
                let meaningful = bytes.iter().filter(|&&b| is_meaningful_ascii_byte(b)).count();
                if !has_flag && meaningful * 2 < bytes.len() {
                    continue;
                }

                let mut score = (meaningful as i32) * 2 + (distinct_bytes.len() as i32);
                if has_flag {
                    score += 1000;
                }
                if start == 0 {
                    score += 5;
                }
                if best.as_ref().is_none_or(|(s, _)| score > *s) {
                    best = Some((score, text));
                }
            }
        }

        if let Some((_, decoded)) = best {
            return Some(decoded);
        }
    }

    // 3-value Morse delay sequence (shortest='.', middle='-', longest=letter separator)
    if distinct.len() == 3 && frames.len() >= 12 {
        let dot = distinct[0];
        let dash = distinct[1];
        let mut raw = String::with_capacity(ratios.len());
        for &r in &ratios {
            if r == dot {
                raw.push('.');
            } else if r == dash {
                raw.push('-');
            } else {
                raw.push(' ');
            }
        }

        let tokens: Vec<&str> = raw.split(' ').filter(|t| !t.is_empty()).collect();
        if tokens.len() >= 5 && tokens.iter().any(|t| t.len() >= 3) {
            let mut decoded = String::with_capacity(tokens.len());
            let mut all_valid = true;
            for tok in &tokens {
                if let Some(ch) = decode_morse_token(tok) {
                    decoded.push(ch);
                } else {
                    all_valid = false;
                    break;
                }
            }
            if all_valid {
                let distinct_chars: HashSet<char> = decoded.chars().collect();
                if distinct_chars.len() >= 4 {
                    return Some(format!("Morse: {decoded}"));
                }
            }
        }
    }

    None
}

fn detect_outlier_flash_frames(
    frames: &[ApngFrameInfo],
    median_delay_ms: u32,
    has_delay_text: bool,
    has_delay_binary: bool,
) -> Vec<ApngOutlierFrame> {
    if frames.len() < 6 || median_delay_ms < 10 || has_delay_binary {
        return Vec::new();
    }

    let mut delay_counts: HashMap<u32, usize> = HashMap::new();
    for frame in frames {
        *delay_counts.entry(frame.delay_ms()).or_insert(0) += 1;
    }
    let (mode_delay_ms, mode_count) = delay_counts
        .into_iter()
        .max_by_key(|&(delay, count)| (count, delay))
        .unwrap_or((median_delay_ms, 0));

    let has_dominant_mode = mode_delay_ms >= 10 && mode_count * 5 >= frames.len() * 3;
    if has_delay_text && !has_dominant_mode {
        return Vec::new();
    }

    // Require a consistent baseline (>= 60% of frames at or above half the median delay)
    let baseline_count = frames
        .iter()
        .filter(|f| f.delay_ms() >= median_delay_ms / 2)
        .count();
    if baseline_count * 5 < frames.len() * 3 {
        return Vec::new();
    }

    let ratio_threshold = median_delay_ms / 4;
    let outliers: Vec<ApngOutlierFrame> = frames
        .iter()
        .filter_map(|f| {
            let d = f.delay_ms();
            let is_ratio_outlier = d <= ratio_threshold;
            let is_flash_vs_mode = has_dominant_mode && d <= 5 && d.saturating_mul(2) < mode_delay_ms;
            if is_ratio_outlier || is_flash_vs_mode {
                Some(ApngOutlierFrame {
                    frame_index: f.frame_index,
                    delay_ms: d,
                    delay_num: f.delay_num,
                    delay_den: f.delay_den,
                })
            } else {
                None
            }
        })
        .collect();

    // True flash frames are a minority of the animation (<= 1/3 of all frames)
    if outliers.is_empty() || outliers.len() * 3 > frames.len() {
        return Vec::new();
    }

    outliers
}

/// Runs fast, header-only APNG forensic checks on all `fcTL` chunks without inflating any pixel data:
/// - **Outlier flash-frame spotlight**: flags rare ultra-short frames hidden inside a normal animation.
/// - **Delay ASCII/UTF-8 decoder**: checks `delay_num` (and `delay_den` fallback) for hidden text/flags.
/// - **Binary / Morse delay decoder**: checks 2-value binary ASCII or 3-value Morse delay patterns.
/// - **`(x_offset, y_offset)` scatter detection**: detects `>= 12` distinct sub-frame coordinates.
///
/// Returns `None` if the document is not an APNG or has no `fcTL` frames.
pub fn analyze_apng_forensics(doc: &PngDocument) -> Option<ApngForensicsReport> {
    let anim = parse_apng_info(doc)?;
    if anim.frames.is_empty() {
        return None;
    }

    let frame_count = anim.frames.len();
    let mut sorted_delays: Vec<u32> = anim.frames.iter().map(ApngFrameInfo::delay_ms).collect();
    sorted_delays.sort_unstable();
    let mid = sorted_delays.len() / 2;
    let median_delay_ms = if !sorted_delays.len().is_multiple_of(2) {
        sorted_delays[mid]
    } else {
        ((sorted_delays[mid - 1] as u64 + sorted_delays[mid] as u64) / 2) as u32
    };

    let delay_nums: Vec<u16> = anim.frames.iter().map(|f| f.delay_num).collect();
    let delay_dens: Vec<u16> = anim.frames.iter().map(|f| f.delay_den).collect();
    let decoded_delay_num_ascii =
        try_decode_delay_text(&delay_nums).or_else(|| try_decode_delay_text(&delay_dens));

    let delay_binary_hint = try_decode_delay_binary_or_morse(&anim.frames);

    let outlier_flash_frames = detect_outlier_flash_frames(
        &anim.frames,
        median_delay_ms,
        decoded_delay_num_ascii.is_some(),
        delay_binary_hint.is_some(),
    );

    let mut offset_points: Vec<(u32, u32)> = Vec::with_capacity(frame_count);
    let mut distinct_offsets: HashSet<(u32, u32)> = HashSet::with_capacity(frame_count);
    let mut min_x = u32::MAX;
    let mut min_y = u32::MAX;
    let mut max_x = 0u32;
    let mut max_y = 0u32;

    for frame in &anim.frames {
        let pt = (frame.x_offset, frame.y_offset);
        offset_points.push(pt);
        distinct_offsets.insert(pt);
        min_x = min_x.min(pt.0);
        min_y = min_y.min(pt.1);
        max_x = max_x.max(pt.0);
        max_y = max_y.max(pt.1);
    }

    let has_varying_offsets = distinct_offsets.len() >= 12;
    let offset_bounds = Some((min_x, min_y, max_x, max_y));

    Some(ApngForensicsReport {
        frame_count,
        median_delay_ms,
        outlier_flash_frames,
        decoded_delay_num_ascii,
        delay_binary_hint,
        has_varying_offsets,
        offset_points,
        offset_bounds,
    })
}

fn fill_solid_rgba(width: u32, height: u32, color: [u8; 4]) -> RgbaImageBuffer {
    let mut buf = RgbaImageBuffer::new_transparent(width, height);
    for px in buf.pixels.chunks_exact_mut(4) {
        px.copy_from_slice(&color);
    }
    buf
}

fn paint_scatter_points(buf: &mut RgbaImageBuffer, screen_pts: &[(i32, i32)], use_4x4: bool) {
    const HALO_COLOR: [u8; 4] = [0x38, 0xBD, 0xF8, 0xFF]; // #38BDF8 sky-cyan
    const CORE_COLOR: [u8; 4] = [0xFF, 0xFF, 0xFF, 0xFF]; // #FFFFFF pure white

    let w = buf.width as i32;
    let h = buf.height as i32;

    // Pass 1: luminous sky-cyan outer square (3x3 or 4x4)
    let halo_range = if use_4x4 { -1..=2 } else { -1..=1 };
    for &(px, py) in screen_pts {
        for dy in halo_range.clone() {
            let y = py + dy;
            if y < 0 || y >= h {
                continue;
            }
            for dx in halo_range.clone() {
                let x = px + dx;
                if x >= 0 && x < w {
                    buf.set_pixel(x as u32, y as u32, HALO_COLOR);
                }
            }
        }
    }

    // Pass 2: crisp bright white core (drawn after all halos so adjacent points stay razor sharp)
    let core_range = if use_4x4 { 0..=1 } else { 0..=0 };
    for &(px, py) in screen_pts {
        for dy in core_range.clone() {
            let y = py + dy;
            if y < 0 || y >= h {
                continue;
            }
            for dx in core_range.clone() {
                let x = px + dx;
                if x >= 0 && x < w {
                    buf.set_pixel(x as u32, y as u32, CORE_COLOR);
                }
            }
        }
    }
}

fn compute_points_bounds(points: &[(u32, u32)]) -> Option<(u32, u32, u32, u32)> {
    let mut iter = points.iter().copied();
    let (mut min_x, mut min_y) = iter.next()?;
    let (mut max_x, mut max_y) = (min_x, min_y);
    for (x, y) in iter {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    Some((min_x, min_y, max_x, max_y))
}

/// Renders a high-contrast 2D scatter plot of `report.offset_points` onto a dark slate (`#0F1420`)
/// canvas using luminous sky-cyan (`#38BDF8`) markers with pure white (`#FFFFFF`) cores.
///
/// - When `auto_zoom` is `true`, automatically crops out any isolated `(0, 0)` default-frame anchor
///   when it bloats the bounding box area by >3x, preserves 1:1 aspect ratio with >=10% padding,
///   and snaps small integer-grid spans to crisp integer pixel scale so bitmap-font flags pop out.
/// - When `auto_zoom` is `false`, plots exact `(x_offset, y_offset)` coordinates directly on a
///   `canvas_w × canvas_h` canvas.
pub fn render_apng_offset_plot(
    report: &ApngForensicsReport,
    canvas_w: u32,
    canvas_h: u32,
    auto_zoom: bool,
) -> RgbaImageBuffer {
    const BG_COLOR: [u8; 4] = [0x0F, 0x14, 0x20, 0xFF]; // #0F1420 dark slate
    const MAX_MANUAL_DIM: u32 = 4096;

    if !auto_zoom {
        let out_w = if canvas_w == 0 {
            640
        } else {
            canvas_w.clamp(1, MAX_MANUAL_DIM)
        };
        let out_h = if canvas_h == 0 {
            320
        } else {
            canvas_h.clamp(1, MAX_MANUAL_DIM)
        };
        let mut img = fill_solid_rgba(out_w, out_h, BG_COLOR);
        let screen_pts: Vec<(i32, i32)> = report
            .offset_points
            .iter()
            .filter_map(|&(x, y)| {
                if x < out_w && y < out_h {
                    Some((x as i32, y as i32))
                } else {
                    None
                }
            })
            .collect();
        paint_scatter_points(&mut img, &screen_pts, false);
        return img;
    }

    let Some(full_bounds) = report
        .offset_bounds
        .or_else(|| compute_points_bounds(&report.offset_points))
    else {
        return fill_solid_rgba(640, 320, BG_COLOR);
    };

    if report.offset_points.is_empty() {
        return fill_solid_rgba(640, 320, BG_COLOR);
    }

    // If frame 0 sits at (0, 0) as the APNG default full-canvas frame while all subsequent sub-frames
    // form a tight remote cluster (< 1/3 of full bounding area), zoom cleanly onto the sub-frame cluster.
    let (plot_points, (min_x, min_y, max_x, max_y)) = if report.offset_points.len() >= 12
        && report.offset_points[0] == (0, 0)
    {
        if let Some(sub_bounds) = compute_points_bounds(&report.offset_points[1..]) {
            let full_area = ((full_bounds.2.saturating_sub(full_bounds.0)) as u64 + 1)
                .saturating_mul((full_bounds.3.saturating_sub(full_bounds.1)) as u64 + 1);
            let sub_area = ((sub_bounds.2.saturating_sub(sub_bounds.0)) as u64 + 1)
                .saturating_mul((sub_bounds.3.saturating_sub(sub_bounds.1)) as u64 + 1);
            if sub_area > 0 && sub_area.saturating_mul(3) < full_area {
                (&report.offset_points[1..], sub_bounds)
            } else {
                (report.offset_points.as_slice(), full_bounds)
            }
        } else {
            (report.offset_points.as_slice(), full_bounds)
        }
    } else {
        (report.offset_points.as_slice(), full_bounds)
    };

    let dx = (max_x.saturating_sub(min_x)) as f64;
    let dy = (max_y.saturating_sub(min_y)) as f64;

    // Target viewport: up to 960x480 with 10% padding on each side (usable 768x384)
    let max_usable_w = 960.0 * 0.80;
    let max_usable_h = 480.0 * 0.80;

    let raw_scale = if dx == 0.0 && dy == 0.0 {
        4.0
    } else if dx == 0.0 {
        max_usable_h / dy
    } else if dy == 0.0 {
        max_usable_w / dx
    } else {
        (max_usable_w / dx).min(max_usable_h / dy)
    };

    // Snap scales >= 2.0 down to integer pixels/unit to avoid sub-pixel jitter on pixel-grid fonts
    let scale = if raw_scale >= 2.0 {
        raw_scale.floor().min(24.0)
    } else {
        raw_scale.max(0.01)
    };

    let plot_w = dx * scale;
    let plot_h = dy * scale;
    let pad_x = (plot_w * 0.10).max(32.0);
    let pad_y = (plot_h * 0.10).max(32.0);

    let out_w = (plot_w + 2.0 * pad_x).round().clamp(640.0, 960.0) as u32;
    let min_h = if plot_h < 96.0 { 160.0 } else { 320.0 };
    let out_h = (plot_h + 2.0 * pad_y).round().clamp(min_h, 480.0) as u32;

    let origin_x = (out_w as f64 - plot_w) * 0.5;
    let origin_y = (out_h as f64 - plot_h) * 0.5;

    let screen_pts: Vec<(i32, i32)> = plot_points
        .iter()
        .map(|&(x, y)| {
            let sx = (origin_x + (x.saturating_sub(min_x) as f64) * scale).round() as i32;
            let sy = (origin_y + (y.saturating_sub(min_y) as f64) * scale).round() as i32;
            (sx, sy)
        })
        .collect();

    let mut img = fill_solid_rgba(out_w, out_h, BG_COLOR);
    let use_4x4 = scale >= 5.0;
    paint_scatter_points(&mut img, &screen_pts, use_4x4);
    img
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::samples::generate_sample_png;
    use crate::types::ValidationSeverity;
    use crate::validator::validate_document;

    #[test]
    fn parses_and_decodes_bouncing_apng_sample() {
        let doc = generate_sample_png("bouncing_apng").unwrap();
        let anim = parse_apng_info(&doc).expect("bouncing_apng must parse as APNG");
        assert_eq!(anim.num_frames, 8);
        assert_eq!(anim.num_plays, 0);
        assert!(anim.default_image_is_frame_0);
        assert_eq!(anim.frames.len(), 8);
        assert!(anim.frames[0].uses_idat);
        assert!(!anim.frames[1].uses_idat);
        assert_eq!(anim.frames[0].delay_ms(), 90);

        let frames = decode_apng_frames(&doc).unwrap();
        assert_eq!(frames.len(), 8);
        // Distinct frames should differ visually (orb is bouncing!)
        assert_ne!(frames[0].0.pixels, frames[4].0.pixels);
        assert_eq!(frames[0].1, 90);
    }

    #[test]
    fn delay_ops_and_loop_count_edits_stay_spec_valid() {
        let mut doc = generate_sample_png("bouncing_apng").unwrap();
        update_frame_delay(&mut doc, 2, 150, 1000).unwrap();
        update_frame_ops(&mut doc, 2, ApngDisposeOp::Background, ApngBlendOp::Over).unwrap();
        update_loop_count(&mut doc, 3).unwrap();

        let anim = parse_apng_info(&doc).unwrap();
        assert_eq!(anim.num_plays, 3);
        assert_eq!(anim.frames[2].delay_num, 150);
        assert_eq!(anim.frames[2].delay_den, 1000);
        assert_eq!(anim.frames[2].delay_ms(), 150);
        assert_eq!(anim.frames[2].dispose_op, ApngDisposeOp::Background);
        assert_eq!(anim.frames[2].blend_op, ApngBlendOp::Over);

        let issues = validate_document(&doc);
        assert!(
            issues.iter().all(|i| i.severity != ValidationSeverity::Error),
            "Unexpected APNG errors: {:?}",
            issues
        );
    }

    #[test]
    fn reorder_apng_frames_swaps_idat_and_fdat_and_renumbers_sequences() {
        let mut doc = generate_sample_png("bouncing_apng").unwrap();
        let before = decode_apng_frames(&doc).unwrap();

        // Move frame 3 into slot 0 (forces fdAT -> IDAT and old IDAT -> fdAT!)
        reorder_apng_frames(&mut doc, 3, 0).unwrap();

        // Must pass full PNG + APNG spec validation with 0 errors
        let issues = validate_document(&doc);
        let errors: Vec<_> = issues
            .iter()
            .filter(|i| i.severity == ValidationSeverity::Error)
            .collect();
        assert!(
            errors.is_empty(),
            "Reordered APNG failed validation: {:?}",
            errors
        );

        let anim = parse_apng_info(&doc).unwrap();
        assert!(anim.default_image_is_frame_0);
        assert_eq!(anim.frames.len(), 8);
        assert!(anim.frames[0].uses_idat);
        assert_eq!(anim.frames[0].sequence_number, 0);
        assert_eq!(anim.frames[1].sequence_number, 1);

        // Decoded frames should match the exact reordered pixels!
        let after = decode_apng_frames(&doc).unwrap();
        assert_eq!(after.len(), 8);
        assert_eq!(after[0].0.pixels, before[3].0.pixels);
        assert_eq!(after[1].0.pixels, before[0].0.pixels);
        assert_eq!(after[2].0.pixels, before[1].0.pixels);
        assert_eq!(after[3].0.pixels, before[2].0.pixels);

        // Also test moving frame 0 to the very end (index 7)
        reorder_apng_frames(&mut doc, 0, 7).unwrap();
        let issues2 = validate_document(&doc);
        assert!(issues2
            .iter()
            .all(|i| i.severity != ValidationSeverity::Error));
        let after2 = decode_apng_frames(&doc).unwrap();
        assert_eq!(after2[7].0.pixels, before[3].0.pixels);
        assert_eq!(after2[0].0.pixels, before[0].0.pixels);
    }

    #[test]
    fn compositor_handles_subframe_offset_blend_over_and_dispose_previous() {
        // Construct a 4x4 RGBA APNG with 3 frames testing Source, Over, and Dispose::Previous
        use crate::optimize::{build_chunk, zlib_compress};
        use crate::types::ColorType;

        let encode_rgba_none = |rgba: &[u8], w: u32, h: u32| -> Vec<u8> {
            let row_len = (w as usize) * 4;
            let mut raw = Vec::with_capacity((row_len + 1) * h as usize);
            for y in 0..(h as usize) {
                raw.push(0); // Filter None
                raw.extend_from_slice(&rgba[y * row_len..(y + 1) * row_len]);
            }
            zlib_compress(&raw, 6).unwrap()
        };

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
        let c_ihdr = build_chunk(&mut doc, ChunkType::IHDR, ihdr.to_bytes().to_vec());
        doc.chunks.push(c_ihdr);

        let mut actl_data = Vec::new();
        actl_data.extend_from_slice(&3u32.to_be_bytes()); // 3 frames
        actl_data.extend_from_slice(&0u32.to_be_bytes());
        let c_actl = build_chunk(&mut doc, ChunkType::ACTL, actl_data);
        doc.chunks.push(c_actl);

        let make_fctl = |seq: u32, w: u32, h: u32, x: u32, y: u32, disp: u8, blend: u8| -> Vec<u8> {
            let mut b = Vec::with_capacity(26);
            b.extend_from_slice(&seq.to_be_bytes());
            b.extend_from_slice(&w.to_be_bytes());
            b.extend_from_slice(&h.to_be_bytes());
            b.extend_from_slice(&x.to_be_bytes());
            b.extend_from_slice(&y.to_be_bytes());
            b.extend_from_slice(&100u16.to_be_bytes());
            b.extend_from_slice(&1000u16.to_be_bytes());
            b.push(disp);
            b.push(blend);
            b
        };

        // Frame 0: solid blue 4x4, Dispose=None, Blend=Source
        let f0_pixels = [0, 0, 200, 255].repeat(16);
        let f0_idat = encode_rgba_none(&f0_pixels, 4, 4);
        let c = build_chunk(&mut doc, ChunkType::FCTL, make_fctl(0, 4, 4, 0, 0, 0, 0));
        doc.chunks.push(c);
        let c = build_chunk(&mut doc, ChunkType::IDAT, f0_idat);
        doc.chunks.push(c);

        // Frame 1: 2x2 semi-transparent red at (1, 1), Dispose=Previous, Blend=Over
        let f1_pixels = [200, 0, 0, 128].repeat(4);
        let f1_raw = encode_rgba_none(&f1_pixels, 2, 2);
        let mut f1_fdat = 2u32.to_be_bytes().to_vec();
        f1_fdat.extend_from_slice(&f1_raw);
        let c = build_chunk(&mut doc, ChunkType::FCTL, make_fctl(1, 2, 2, 1, 1, 2, 1));
        doc.chunks.push(c);
        let c = build_chunk(&mut doc, ChunkType::FDAT, f1_fdat);
        doc.chunks.push(c);

        // Frame 2: 1x1 green at (0, 0), Dispose=None, Blend=Source
        let f2_pixels = vec![0, 255, 0, 255];
        let f2_raw = encode_rgba_none(&f2_pixels, 1, 1);
        let mut f2_fdat = 4u32.to_be_bytes().to_vec();
        f2_fdat.extend_from_slice(&f2_raw);
        let c = build_chunk(&mut doc, ChunkType::FCTL, make_fctl(3, 1, 1, 0, 0, 0, 0));
        doc.chunks.push(c);
        let c = build_chunk(&mut doc, ChunkType::FDAT, f2_fdat);
        doc.chunks.push(c);

        let c_iend = build_chunk(&mut doc, ChunkType::IEND, Vec::new());
        doc.chunks.push(c_iend);

        let decoded = decode_apng_frames(&doc).unwrap();
        assert_eq!(decoded.len(), 3);
        // Frame 0: solid blue at (1, 1)
        assert_eq!(decoded[0].0.get_pixel(1, 1), Some([0, 0, 200, 255]));
        // Frame 1: red blended over blue at (1, 1) -> purple (~100, 0, ~100, 255)
        let f1_px = decoded[1].0.get_pixel(1, 1).unwrap();
        assert!(f1_px[0] > 90 && f1_px[0] < 110);
        assert!(f1_px[2] > 90 && f1_px[2] < 110);
        assert_eq!(f1_px[3], 255);
        // Frame 2: Dispose::Previous restored blue at (1, 1), and drew green at (0, 0)!
        assert_eq!(decoded[2].0.get_pixel(1, 1), Some([0, 0, 200, 255]));
        assert_eq!(decoded[2].0.get_pixel(0, 0), Some([0, 255, 0, 255]));
    }

    #[test]
    fn decode_apng_rejects_huge_and_invalid_ihdr_without_panic() {
        use crate::optimize::build_chunk;
        use crate::types::ColorType;

        // Huge u32::MAX x u32::MAX canvas must return ImageTooLarge, never panic/OOM
        let mut doc = PngDocument::new_empty();
        let bad_ihdr = IhdrInfo {
            width: u32::MAX,
            height: u32::MAX,
            bit_depth: 8,
            color_type: ColorType::Rgba,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        let c = build_chunk(&mut doc, ChunkType::IHDR, bad_ihdr.to_bytes().to_vec());
        doc.chunks.push(c);
        let c = build_chunk(&mut doc, ChunkType::ACTL, [0, 0, 0, 1, 0, 0, 0, 0].to_vec());
        doc.chunks.push(c);
        assert!(matches!(
            decode_apng_frames(&doc),
            Err(CoreError::ImageTooLarge { .. })
        ));

        // Invalid bit_depth = 3 must return InvalidIhdr
        let mut bad_bd = generate_sample_png("bouncing_apng").unwrap();
        let ihdr_c = bad_bd
            .chunks
            .iter_mut()
            .find(|c| c.chunk_type == ChunkType::IHDR)
            .unwrap();
        ihdr_c.data[8] = 3;
        refresh_chunk_crc(ihdr_c);
        assert!(matches!(
            decode_apng_frames(&bad_bd),
            Err(CoreError::InvalidIhdr(_))
        ));
    }

    #[test]
    fn reorder_apng_preserves_pre_idat_chunks_placed_between_fctl0_and_idat() {
        use crate::optimize::build_chunk;

        let mut doc = generate_sample_png("bouncing_apng").unwrap();
        let fctl0_idx = doc
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::FCTL)
            .unwrap();
        // Insert a legal pHYs chunk between fcTL#0 and IDAT
        let mut phys_data = Vec::new();
        phys_data.extend_from_slice(&2835u32.to_be_bytes());
        phys_data.extend_from_slice(&2835u32.to_be_bytes());
        phys_data.push(1);
        let phys = build_chunk(&mut doc, ChunkType::PHYS, phys_data);
        doc.chunks.insert(fctl0_idx + 1, phys);

        reorder_apng_frames(&mut doc, 0, 3).unwrap();

        let phys_pos = doc
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::PHYS)
            .unwrap();
        let idat_pos = doc
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::IDAT)
            .unwrap();
        assert!(phys_pos < idat_pos, "pHYs must stay strictly before IDAT");

        let issues = validate_document(&doc);
        let errors: Vec<_> = issues
            .iter()
            .filter(|i| i.severity == ValidationSeverity::Error)
            .collect();
        assert!(
            errors.is_empty(),
            "Validation errors after reorder with interleaved pHYs: {:?}",
            errors
        );
    }

    /// Helper: builds a minimal header-only APNG (`IHDR` + `acTL` + N `fcTL` + `IEND`)
    /// for fast unit testing of `analyze_apng_forensics`.
    fn build_synthetic_fctl_apng(
        canvas_w: u32,
        canvas_h: u32,
        specs: &[(u32, u32, u16, u16)], // (x_offset, y_offset, delay_num, delay_den)
    ) -> PngDocument {
        use crate::optimize::build_chunk;
        use crate::types::ColorType;

        let mut doc = PngDocument::new_empty();
        let ihdr = IhdrInfo {
            width: canvas_w,
            height: canvas_h,
            bit_depth: 8,
            color_type: ColorType::Rgba,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        let c = build_chunk(&mut doc, ChunkType::IHDR, ihdr.to_bytes().to_vec());
        doc.chunks.push(c);

        let mut actl = Vec::with_capacity(8);
        actl.extend_from_slice(&(specs.len() as u32).to_be_bytes());
        actl.extend_from_slice(&0u32.to_be_bytes());
        let c = build_chunk(&mut doc, ChunkType::ACTL, actl);
        doc.chunks.push(c);

        for (i, &(x, y, num, den)) in specs.iter().enumerate() {
            let mut fctl = Vec::with_capacity(26);
            fctl.extend_from_slice(&(i as u32).to_be_bytes());
            fctl.extend_from_slice(&1u32.to_be_bytes()); // width
            fctl.extend_from_slice(&1u32.to_be_bytes()); // height
            fctl.extend_from_slice(&x.to_be_bytes());
            fctl.extend_from_slice(&y.to_be_bytes());
            fctl.extend_from_slice(&num.to_be_bytes());
            fctl.extend_from_slice(&den.to_be_bytes());
            fctl.push(0); // dispose_op
            fctl.push(0); // blend_op
            let c = build_chunk(&mut doc, ChunkType::FCTL, fctl);
            doc.chunks.push(c);
        }

        let c = build_chunk(&mut doc, ChunkType::IEND, Vec::new());
        doc.chunks.push(c);
        doc
    }

    #[test]
    fn forensics_returns_none_for_static_png_and_clean_for_bouncing_apng() {
        let static_doc = generate_sample_png("studio_demo").unwrap();
        assert!(analyze_apng_forensics(&static_doc).is_none());

        let bouncing = generate_sample_png("bouncing_apng").unwrap();
        let report = analyze_apng_forensics(&bouncing).expect("bouncing_apng must produce report");
        assert_eq!(report.frame_count, 8);
        assert_eq!(report.median_delay_ms, 90);
        assert!(
            report.outlier_flash_frames.is_empty(),
            "uniform bouncing_apng must not flag outlier flash frames"
        );
        assert!(
            report.decoded_delay_num_ascii.is_none(),
            "uniform 90ms ('Z') must not false-trigger delay ASCII decoder"
        );
        assert!(report.delay_binary_hint.is_none());
        assert!(!report.has_varying_offsets);
        assert_eq!(report.offset_points.len(), 8);
        assert_eq!(report.offset_bounds, Some((0, 0, 0, 0)));
        assert!(!report.has_any_finding());
    }

    #[test]
    fn forensics_spots_outlier_flash_frames_like_misc38() {
        let flash_indices = [8usize, 16, 35, 39];
        let mut specs = Vec::with_capacity(44);
        for i in 0..44 {
            if flash_indices.contains(&i) {
                specs.push((0, 0, 1, 1000)); // 1ms flash frame
            } else {
                specs.push((0, 0, 1, 50)); // 20ms normal frame
            }
        }
        let doc = build_synthetic_fctl_apng(900, 150, &specs);
        let report = analyze_apng_forensics(&doc).unwrap();
        assert_eq!(report.frame_count, 44);
        assert_eq!(report.median_delay_ms, 20);
        let spotted: Vec<usize> = report
            .outlier_flash_frames
            .iter()
            .map(|f| f.frame_index)
            .collect();
        assert_eq!(spotted, vec![8, 16, 35, 39]);
        for f in &report.outlier_flash_frames {
            assert_eq!(f.delay_ms, 1);
            assert_eq!(f.delay_num, 1);
            assert_eq!(f.delay_den, 1000);
        }
        assert!(report.decoded_delay_num_ascii.is_none());
        assert!(report.delay_binary_hint.is_none());
        assert!(!report.has_varying_offsets);
        assert!(report.has_any_finding());
    }

    #[test]
    fn forensics_decodes_delay_num_utf8_and_delay_den_fallback() {
        // 1. UTF-8 CJK + ASCII flag in delay_num (misc40-like)
        let secret = "套娃测试ctfshow{apng_delay_utf8_ok}";
        let specs: Vec<(u32, u32, u16, u16)> = secret
            .as_bytes()
            .iter()
            .map(|&b| (0, 0, b as u16, 1000))
            .collect();
        let doc = build_synthetic_fctl_apng(900, 150, &specs);
        let report = analyze_apng_forensics(&doc).unwrap();
        assert_eq!(report.decoded_delay_num_ascii.as_deref(), Some(secret));
        assert!(report.outlier_flash_frames.is_empty());
        assert!(report.has_any_finding());

        // 2. Fallback to delay_den when delay_num is uniform
        let secret_den = "flag{hidden_in_delay_den}";
        let specs_den: Vec<(u32, u32, u16, u16)> = secret_den
            .as_bytes()
            .iter()
            .map(|&b| (0, 0, 1, b as u16))
            .collect();
        let doc_den = build_synthetic_fctl_apng(100, 100, &specs_den);
        let report_den = analyze_apng_forensics(&doc_den).unwrap();
        assert_eq!(
            report_den.decoded_delay_num_ascii.as_deref(),
            Some(secret_den)
        );

        // 3. Uniform 'd' (100ms) across 50 frames must NOT false-trigger
        let uniform_specs = vec![(0, 0, 100, 1000); 50];
        let uniform_doc = build_synthetic_fctl_apng(100, 100, &uniform_specs);
        let uniform_report = analyze_apng_forensics(&uniform_doc).unwrap();
        assert!(uniform_report.decoded_delay_num_ascii.is_none());
        assert!(!uniform_report.has_any_finding());
    }

    #[test]
    fn forensics_decodes_binary_and_morse_delays_without_alternating_fp() {
        // 1. 2-value binary ASCII (low=0, high=1)
        let msg = b"flag{bin01}";
        let mut specs_normal = Vec::with_capacity(msg.len() * 8);
        let mut specs_inverted = Vec::with_capacity(msg.len() * 8);
        for &byte in msg {
            for bit_pos in (0..8).rev() {
                let bit = (byte >> bit_pos) & 1;
                specs_normal.push((0, 0, if bit == 1 { 50 } else { 10 }, 1000));
                specs_inverted.push((0, 0, if bit == 1 { 10 } else { 50 }, 1000));
            }
        }
        let r1 = analyze_apng_forensics(&build_synthetic_fctl_apng(64, 64, &specs_normal)).unwrap();
        assert_eq!(r1.delay_binary_hint.as_deref(), Some("flag{bin01}"));
        assert!(r1.outlier_flash_frames.is_empty());

        let r2 =
            analyze_apng_forensics(&build_synthetic_fctl_apng(64, 64, &specs_inverted)).unwrap();
        assert_eq!(r2.delay_binary_hint.as_deref(), Some("flag{bin01}"));
        assert!(r2.outlier_flash_frames.is_empty());

        // 2. Simple alternating [10ms, 20ms, 10ms, 20ms, ...] ("UUUU") must NOT false-trigger
        let mut alternating = Vec::with_capacity(32);
        for i in 0..32u32 {
            alternating.push((0, 0, if i.is_multiple_of(2) { 10 } else { 20 }, 1000));
        }
        let r_alt =
            analyze_apng_forensics(&build_synthetic_fctl_apng(64, 64, &alternating)).unwrap();
        assert!(r_alt.delay_binary_hint.is_none());

        // 3. 3-value Morse code ("CTFSHOW")
        let morse = "-.-. - ..-. ... .... --- .--";
        let morse_specs: Vec<(u32, u32, u16, u16)> = morse
            .chars()
            .map(|c| match c {
                '.' => (0, 0, 100, 1000),
                '-' => (0, 0, 300, 1000),
                _ => (0, 0, 700, 1000),
            })
            .collect();
        let r_morse =
            analyze_apng_forensics(&build_synthetic_fctl_apng(64, 64, &morse_specs)).unwrap();
        assert_eq!(r_morse.delay_binary_hint.as_deref(), Some("Morse: CTFSHOW"));
    }

    #[test]
    fn forensics_detects_varying_offsets_and_renders_crisp_scatter_plot() {
        // Frame 0 at (0, 0) default canvas + 30 points forming a tight horizontal banner at x=120..150, y=46..52
        let mut specs = vec![(0u32, 0u32, 100u16, 1000u16)];
        for i in 0..30u32 {
            specs.push((120 + i, 46 + (i % 7), 100, 1000));
        }
        let doc = build_synthetic_fctl_apng(900, 150, &specs);
        let report = analyze_apng_forensics(&doc).unwrap();
        assert_eq!(report.frame_count, 31);
        assert!(report.has_varying_offsets);
        assert_eq!(report.offset_points.len(), 31);
        assert_eq!(report.offset_bounds, Some((0, 0, 149, 52)));
        assert!(report.decoded_delay_num_ascii.is_none());
        assert!(report.outlier_flash_frames.is_empty());
        assert!(report.has_any_finding());

        // Auto-zoom scatter plot
        let zoomed = render_apng_offset_plot(&report, 900, 150, true);
        assert!((640..=960).contains(&zoomed.width));
        assert!((160..=480).contains(&zoomed.height));
        // Corner background must be clean dark slate #0F1420
        assert_eq!(zoomed.get_pixel(0, 0), Some([0x0F, 0x14, 0x20, 0xFF]));
        let white_cores = zoomed
            .pixels
            .chunks_exact(4)
            .filter(|px| *px == [0xFF, 0xFF, 0xFF, 0xFF])
            .count();
        let cyan_halos = zoomed
            .pixels
            .chunks_exact(4)
            .filter(|px| *px == [0x38, 0xBD, 0xF8, 0xFF])
            .count();
        assert!(white_cores >= 30, "expected >=30 white cores, got {white_cores}");
        assert!(cyan_halos > white_cores, "expected cyan halos around cores");

        // Exact 1:1 canvas scatter plot
        let exact = render_apng_offset_plot(&report, 900, 150, false);
        assert_eq!((exact.width, exact.height), (900, 150));
        assert_eq!(exact.get_pixel(120, 46), Some([0xFF, 0xFF, 0xFF, 0xFF]));
        assert_eq!(exact.get_pixel(120, 45), Some([0x38, 0xBD, 0xF8, 0xFF]));
        assert_eq!(exact.get_pixel(899, 149), Some([0x0F, 0x14, 0x20, 0xFF]));

        // Empty / zero-size safety check (must never panic)
        let empty_report = ApngForensicsReport {
            frame_count: 0,
            median_delay_ms: 0,
            outlier_flash_frames: Vec::new(),
            decoded_delay_num_ascii: None,
            delay_binary_hint: None,
            has_varying_offsets: false,
            offset_points: Vec::new(),
            offset_bounds: None,
        };
        let empty_zoom = render_apng_offset_plot(&empty_report, 0, 0, true);
        assert_eq!((empty_zoom.width, empty_zoom.height), (640, 320));
        let empty_exact = render_apng_offset_plot(&empty_report, 0, 0, false);
        assert_eq!((empty_exact.width, empty_exact.height), (640, 320));
    }

    fn extract_first_png_from_zip(zip_bytes: &[u8]) -> Option<Vec<u8>> {
        use flate2::read::DeflateDecoder;
        use std::io::Read;

        // Locate End of Central Directory (PK\x05\x06) to read exact Central Directory sizes
        let eocd_pos = zip_bytes
            .windows(4)
            .rposition(|w| w == b"PK\x05\x06")?;
        if eocd_pos + 22 > zip_bytes.len() {
            return None;
        }
        let cd_size = u32::from_le_bytes(zip_bytes[eocd_pos + 12..eocd_pos + 16].try_into().ok()?)
            as usize;
        let cd_offset = u32::from_le_bytes(zip_bytes[eocd_pos + 16..eocd_pos + 20].try_into().ok()?)
            as usize;
        let cd_end = cd_offset.checked_add(cd_size)?.min(zip_bytes.len());

        let mut pos = cd_offset;
        while pos + 46 <= cd_end && &zip_bytes[pos..pos + 4] == b"PK\x01\x02" {
            let method = u16::from_le_bytes([zip_bytes[pos + 10], zip_bytes[pos + 11]]);
            let comp_size =
                u32::from_le_bytes(zip_bytes[pos + 20..pos + 24].try_into().ok()?) as usize;
            let name_len = u16::from_le_bytes([zip_bytes[pos + 28], zip_bytes[pos + 29]]) as usize;
            let extra_len = u16::from_le_bytes([zip_bytes[pos + 30], zip_bytes[pos + 31]]) as usize;
            let comment_len =
                u16::from_le_bytes([zip_bytes[pos + 32], zip_bytes[pos + 33]]) as usize;
            let lfh_offset =
                u32::from_le_bytes(zip_bytes[pos + 42..pos + 46].try_into().ok()?) as usize;

            let name_end = pos + 46 + name_len;
            let name = std::str::from_utf8(zip_bytes.get(pos + 46..name_end)?).ok()?;
            pos = name_end + extra_len + comment_len;

            if !name.to_ascii_lowercase().ends_with(".png") {
                continue;
            }
            if lfh_offset + 30 > zip_bytes.len() || &zip_bytes[lfh_offset..lfh_offset + 4] != b"PK\x03\x04" {
                continue;
            }
            let l_name_len =
                u16::from_le_bytes([zip_bytes[lfh_offset + 26], zip_bytes[lfh_offset + 27]])
                    as usize;
            let l_extra_len =
                u16::from_le_bytes([zip_bytes[lfh_offset + 28], zip_bytes[lfh_offset + 29]])
                    as usize;
            let data_start = lfh_offset + 30 + l_name_len + l_extra_len;
            let data_end = data_start.checked_add(comp_size)?;
            let compressed = zip_bytes.get(data_start..data_end)?;

            return match method {
                0 => Some(compressed.to_vec()),
                8 => {
                    let mut dec = DeflateDecoder::new(compressed);
                    let mut out = Vec::new();
                    dec.read_to_end(&mut out).ok()?;
                    Some(out)
                }
                _ => None,
            };
        }
        None
    }

    #[test]
    fn forensics_verifies_real_ctfshow_misc38_40_47_when_present() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("ctf_challenges")
            .join("ctfshow");
        let p38 = dir.join("misc38.zip");
        let p40 = dir.join("misc40.zip");
        let p47 = dir.join("misc47.zip");
        if !p38.exists() || !p40.exists() || !p47.exists() {
            return;
        }

        // 1. misc38.png: 44 frames, 4 flash frames (#8, #16, #35, #39) at 1ms vs 20ms median
        let png38 = extract_first_png_from_zip(&std::fs::read(&p38).unwrap()).unwrap();
        let doc38 = PngDocument::from_bytes(&png38).unwrap();
        let t0 = std::time::Instant::now();
        let r38 = analyze_apng_forensics(&doc38).expect("misc38 must analyze as APNG");
        let dt38 = t0.elapsed();
        assert_eq!(r38.frame_count, 44);
        assert_eq!(r38.median_delay_ms, 20);
        let flash_idxs: Vec<usize> = r38
            .outlier_flash_frames
            .iter()
            .map(|f| f.frame_index)
            .collect();
        assert_eq!(flash_idxs, vec![8, 16, 35, 39]);
        assert!(r38.decoded_delay_num_ascii.is_none());
        assert!(r38.delay_binary_hint.is_none());
        assert!(!r38.has_varying_offsets);
        assert!(r38.has_any_finding());

        // 2. misc40.png: 68 frames, delay_num spells UTF-8 flag
        let png40 = extract_first_png_from_zip(&std::fs::read(&p40).unwrap()).unwrap();
        let doc40 = PngDocument::from_bytes(&png40).unwrap();
        let t0 = std::time::Instant::now();
        let r40 = analyze_apng_forensics(&doc40).expect("misc40 must analyze as APNG");
        let dt40 = t0.elapsed();
        assert_eq!(r40.frame_count, 68);
        assert_eq!(
            r40.decoded_delay_num_ascii.as_deref(),
            Some("套娃缝合，狗都不做ctfshow{95ca0297dff0f6b1bdaca394a6fcb95b}")
        );
        assert!(r40.outlier_flash_frames.is_empty());
        assert!(r40.delay_binary_hint.is_none());
        assert!(!r40.has_varying_offsets);
        assert!(r40.has_any_finding());

        // 3. misc47.png: 563 frames, varying (x_offset, y_offset) scatter plot spells flag
        let png47 = extract_first_png_from_zip(&std::fs::read(&p47).unwrap()).unwrap();
        let doc47 = PngDocument::from_bytes(&png47).unwrap();
        let t0 = std::time::Instant::now();
        let r47 = analyze_apng_forensics(&doc47).expect("misc47 must analyze as APNG");
        let dt47 = t0.elapsed();
        assert_eq!(r47.frame_count, 563);
        assert_eq!(r47.median_delay_ms, 100);
        assert!(r47.has_varying_offsets);
        assert_eq!(r47.offset_points.len(), 563);
        assert_eq!(r47.offset_bounds, Some((0, 0, 342, 52)));
        assert!(r47.outlier_flash_frames.is_empty());
        assert!(r47.decoded_delay_num_ascii.is_none());
        assert!(r47.delay_binary_hint.is_none());
        assert!(r47.has_any_finding());

        let zoomed47 = render_apng_offset_plot(&r47, 900, 150, true);
        let exact47 = render_apng_offset_plot(&r47, 900, 150, false);
        assert_eq!((exact47.width, exact47.height), (900, 150));
        assert!((640..=960).contains(&zoomed47.width));
        assert!((160..=480).contains(&zoomed47.height));

        eprintln!(
            "CTFshow APNG forensics timings: misc38={:?}, misc40={:?}, misc47={:?}, zoomed47={}x{}",
            dt38, dt40, dt47, zoomed47.width, zoomed47.height
        );
    }

    #[test]
    fn malformed_fctl_isolates_subsequent_fdat_from_previous_frame() {
        use crate::optimize::{build_chunk, zlib_compress};

        let mut doc = PngDocument::new_empty();
        let ihdr = IhdrInfo {
            width: 2,
            height: 2,
            bit_depth: 8,
            color_type: ColorType::Rgba,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        let c = build_chunk(&mut doc, ChunkType::IHDR, ihdr.to_bytes().to_vec());
        doc.chunks.push(c);
        let mut actl = Vec::new();
        actl.extend_from_slice(&3u32.to_be_bytes());
        actl.extend_from_slice(&0u32.to_be_bytes());
        let c = build_chunk(&mut doc, ChunkType::ACTL, actl);
        doc.chunks.push(c);

        let make_fctl = |seq: u32| -> Vec<u8> {
            let mut b = Vec::with_capacity(26);
            b.extend_from_slice(&seq.to_be_bytes());
            b.extend_from_slice(&2u32.to_be_bytes());
            b.extend_from_slice(&2u32.to_be_bytes());
            b.extend_from_slice(&0u32.to_be_bytes());
            b.extend_from_slice(&0u32.to_be_bytes());
            b.extend_from_slice(&50u16.to_be_bytes());
            b.extend_from_slice(&1000u16.to_be_bytes());
            b.push(0);
            b.push(0);
            b
        };
        let solid_zlib = |px: [u8; 4]| -> Vec<u8> {
            let mut raw = Vec::new();
            for _ in 0..2 {
                raw.push(0);
                raw.extend_from_slice(&px);
                raw.extend_from_slice(&px);
            }
            zlib_compress(&raw, 6).unwrap()
        };

        // Frame 0 (valid, uses IDAT)
        let c = build_chunk(&mut doc, ChunkType::FCTL, make_fctl(0));
        doc.chunks.push(c);
        let c = build_chunk(&mut doc, ChunkType::IDAT, solid_zlib([255, 0, 0, 255]));
        doc.chunks.push(c);

        // Frame 1 (valid, uses fdAT#2)
        let c = build_chunk(&mut doc, ChunkType::FCTL, make_fctl(1));
        doc.chunks.push(c);
        let mut fdat1 = 2u32.to_be_bytes().to_vec();
        fdat1.extend_from_slice(&solid_zlib([0, 255, 0, 255]));
        let fdat1_chunk = build_chunk(&mut doc, ChunkType::FDAT, fdat1);
        let fdat1_id = fdat1_chunk.id;
        doc.chunks.push(fdat1_chunk);

        // Malformed fcTL (only 10 bytes != 26) followed by its fdAT#4 — MUST NOT merge into Frame 1!
        let c = build_chunk(&mut doc, ChunkType::FCTL, vec![0u8; 10]);
        doc.chunks.push(c);
        let mut orphan_fdat = 4u32.to_be_bytes().to_vec();
        orphan_fdat.extend_from_slice(&solid_zlib([0, 0, 255, 255]));
        let c = build_chunk(&mut doc, ChunkType::FDAT, orphan_fdat);
        doc.chunks.push(c);

        let c = build_chunk(&mut doc, ChunkType::IEND, Vec::new());
        doc.chunks.push(c);

        let anim = parse_apng_info(&doc).unwrap();
        assert_eq!(anim.frames.len(), 2);
        assert_eq!(anim.frames[1].data_chunk_ids, vec![fdat1_id]);

        let frames = decode_apng_frames_with_options(&doc, &PreviewOptions::default()).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].image.get_pixel(0, 0), Some([255, 0, 0, 255]));
        assert_eq!(frames[1].image.get_pixel(0, 0), Some([0, 255, 0, 255]));
    }

    #[test]
    fn truncated_and_corrupt_fdat_preserve_previous_canvas_without_wiping() {
        use crate::optimize::{build_chunk, zlib_compress};

        let mut doc = PngDocument::new_empty();
        let ihdr = IhdrInfo {
            width: 2,
            height: 4,
            bit_depth: 8,
            color_type: ColorType::Rgba,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        let c = build_chunk(&mut doc, ChunkType::IHDR, ihdr.to_bytes().to_vec());
        doc.chunks.push(c);
        let mut actl = Vec::new();
        actl.extend_from_slice(&3u32.to_be_bytes());
        actl.extend_from_slice(&0u32.to_be_bytes());
        let c = build_chunk(&mut doc, ChunkType::ACTL, actl);
        doc.chunks.push(c);

        let make_fctl = |seq: u32| -> Vec<u8> {
            let mut b = Vec::with_capacity(26);
            b.extend_from_slice(&seq.to_be_bytes());
            b.extend_from_slice(&2u32.to_be_bytes());
            b.extend_from_slice(&4u32.to_be_bytes());
            b.extend_from_slice(&0u32.to_be_bytes());
            b.extend_from_slice(&0u32.to_be_bytes());
            b.extend_from_slice(&50u16.to_be_bytes());
            b.extend_from_slice(&1000u16.to_be_bytes());
            b.push(0); // DisposeOp::None
            b.push(0); // BlendOp::Source
            b
        };

        // Frame 0: solid blue 2x4
        let mut raw0 = Vec::new();
        for _ in 0..4 {
            raw0.push(0);
            raw0.extend_from_slice(&[0, 0, 220, 255, 0, 0, 220, 255]);
        }
        let c = build_chunk(&mut doc, ChunkType::FCTL, make_fctl(0));
        doc.chunks.push(c);
        let c = build_chunk(&mut doc, ChunkType::IDAT, zlib_compress(&raw0, 6).unwrap());
        doc.chunks.push(c);

        // Frame 1: truncated zlib stream containing ONLY 2 rows of green (rows 2..4 missing!)
        // Under BlendOp::Source, rows 0..2 become green while rows 2..4 MUST keep blue from Frame 0!
        let mut raw1_short = Vec::new();
        for _ in 0..2 {
            raw1_short.push(0);
            raw1_short.extend_from_slice(&[0, 200, 0, 255, 0, 200, 0, 255]);
        }
        let mut fdat1 = 2u32.to_be_bytes().to_vec();
        fdat1.extend_from_slice(&zlib_compress(&raw1_short, 6).unwrap());
        let c = build_chunk(&mut doc, ChunkType::FCTL, make_fctl(1));
        doc.chunks.push(c);
        let c = build_chunk(&mut doc, ChunkType::FDAT, fdat1);
        doc.chunks.push(c);

        // Frame 2: completely corrupt zlib bytes — MUST NOT error out or wipe canvas!
        let mut fdat2 = 4u32.to_be_bytes().to_vec();
        fdat2.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0x11]);
        let c = build_chunk(&mut doc, ChunkType::FCTL, make_fctl(3));
        doc.chunks.push(c);
        let c = build_chunk(&mut doc, ChunkType::FDAT, fdat2);
        doc.chunks.push(c);

        let c = build_chunk(&mut doc, ChunkType::IEND, Vec::new());
        doc.chunks.push(c);

        let frames = decode_apng_frames_with_options(&doc, &PreviewOptions::default()).unwrap();
        assert_eq!(frames.len(), 3);
        assert!(!frames[0].truncated);
        assert!(frames[1].truncated);
        assert!(!frames[1].warnings.is_empty());
        // Row 0 updated to green, Row 3 preserved blue from frame 0!
        assert_eq!(frames[1].image.get_pixel(0, 0), Some([0, 200, 0, 255]));
        assert_eq!(frames[1].image.get_pixel(0, 3), Some([0, 0, 220, 255]));
        // Frame 2 preserved frame 1's canvas instead of blanking out!
        assert!(frames[2].truncated);
        assert!(!frames[2].warnings.is_empty());
        assert_eq!(frames[2].image.get_pixel(0, 0), Some([0, 200, 0, 255]));
        assert_eq!(frames[2].image.get_pixel(0, 3), Some([0, 0, 220, 255]));
    }

    #[test]
    fn apng_16bit_compositing_precision_dispose_and_non_default_image() {
        use crate::optimize::{build_chunk, zlib_compress};

        let encode_rgba16 = |px: [u16; 4]| -> Vec<u8> {
            let mut raw = Vec::with_capacity(9);
            raw.push(0); // Filter None
            for ch in px {
                raw.extend_from_slice(&ch.to_be_bytes());
            }
            zlib_compress(&raw, 6).unwrap()
        };

        let make_fctl = |seq: u32, w: u32, h: u32, x: u32, y: u32, disp: u8, blend: u8| -> Vec<u8> {
            let mut b = Vec::with_capacity(26);
            b.extend_from_slice(&seq.to_be_bytes());
            b.extend_from_slice(&w.to_be_bytes());
            b.extend_from_slice(&h.to_be_bytes());
            b.extend_from_slice(&x.to_be_bytes());
            b.extend_from_slice(&y.to_be_bytes());
            b.extend_from_slice(&40u16.to_be_bytes());
            b.extend_from_slice(&1000u16.to_be_bytes());
            b.push(disp);
            b.push(blend);
            b
        };

        // 1. 16-bit RGBA APNG with 25 repeated BlendOp::Over layers each having alpha = 0x00FF (255/65535).
        //    If truncated to 8-bit before blending, alpha>>8 == 0 so red would stay 0!
        //    With exact 16-bit Porter-Duff compositing, red accumulates visibly (> 20 in 8-bit).
        let mut doc16 = PngDocument::new_empty();
        let ihdr16 = IhdrInfo {
            width: 1,
            height: 1,
            bit_depth: 16,
            color_type: ColorType::Rgba,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        let c = build_chunk(&mut doc16, ChunkType::IHDR, ihdr16.to_bytes().to_vec());
        doc16.chunks.push(c);
        let mut actl = Vec::new();
        actl.extend_from_slice(&28u32.to_be_bytes());
        actl.extend_from_slice(&0u32.to_be_bytes());
        let c = build_chunk(&mut doc16, ChunkType::ACTL, actl);
        doc16.chunks.push(c);

        // Frame 0: opaque black [0, 0, 0, 65535]
        let c = build_chunk(&mut doc16, ChunkType::FCTL, make_fctl(0, 1, 1, 0, 0, 0, 0));
        doc16.chunks.push(c);
        let c = build_chunk(&mut doc16, ChunkType::IDAT, encode_rgba16([0, 0, 0, 65535]));
        doc16.chunks.push(c);

        let mut seq = 1u32;
        for _ in 0..25 {
            let c = build_chunk(&mut doc16, ChunkType::FCTL, make_fctl(seq, 1, 1, 0, 0, 0, 1));
            doc16.chunks.push(c);
            seq += 1;
            let mut fdat = seq.to_be_bytes().to_vec();
            fdat.extend_from_slice(&encode_rgba16([65535, 0, 0, 0x00FF]));
            let c = build_chunk(&mut doc16, ChunkType::FDAT, fdat);
            doc16.chunks.push(c);
            seq += 1;
        }
        // Frame 26: green with DisposeOp::Previous (2) so Frame 27 sees accumulated red again
        let c = build_chunk(&mut doc16, ChunkType::FCTL, make_fctl(seq, 1, 1, 0, 0, 2, 0));
        doc16.chunks.push(c);
        seq += 1;
        let mut fdat_prev = seq.to_be_bytes().to_vec();
        fdat_prev.extend_from_slice(&encode_rgba16([0, 65535, 0, 65535]));
        let c = build_chunk(&mut doc16, ChunkType::FDAT, fdat_prev);
        doc16.chunks.push(c);
        seq += 1;

        // Frame 27: transparent overlay (alpha=0) reveals restored 16-bit canvas from before Frame 26
        let c = build_chunk(&mut doc16, ChunkType::FCTL, make_fctl(seq, 1, 1, 0, 0, 1, 1));
        doc16.chunks.push(c);
        seq += 1;
        let mut fdat_check = seq.to_be_bytes().to_vec();
        fdat_check.extend_from_slice(&encode_rgba16([0, 0, 0, 0]));
        let c = build_chunk(&mut doc16, ChunkType::FDAT, fdat_check);
        doc16.chunks.push(c);

        let c = build_chunk(&mut doc16, ChunkType::IEND, Vec::new());
        doc16.chunks.push(c);

        let frames16 = decode_apng_frames_with_options(&doc16, &PreviewOptions::default()).unwrap();
        assert_eq!(frames16.len(), 28);
        let accumulated = frames16[25].image.get_pixel(0, 0).unwrap();
        assert!(
            accumulated[0] >= 20,
            "16-bit BlendOp::Over must accumulate 0x00FF alpha layers, got {:?}",
            accumulated
        );
        assert_eq!(frames16[26].image.get_pixel(0, 0), Some([0, 255, 0, 255]));
        assert_eq!(frames16[27].image.get_pixel(0, 0), Some(accumulated));

        // 2. Non-default-image APNG (IDAT is NOT part of animation!) + frame 0 DisposeOp::Previous -> Background
        //    + sub-rectangle clipping out of canvas bounds
        let mut non_def = PngDocument::new_empty();
        let ihdr8 = IhdrInfo {
            width: 2,
            height: 2,
            bit_depth: 8,
            color_type: ColorType::Rgba,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        let encode_2x2 = |px: [u8; 4]| -> Vec<u8> {
            let mut raw = Vec::new();
            for _ in 0..2 {
                raw.push(0);
                raw.extend_from_slice(&px);
                raw.extend_from_slice(&px);
            }
            zlib_compress(&raw, 6).unwrap()
        };
        let c = build_chunk(&mut non_def, ChunkType::IHDR, ihdr8.to_bytes().to_vec());
        non_def.chunks.push(c);
        let mut actl2 = Vec::new();
        actl2.extend_from_slice(&2u32.to_be_bytes());
        actl2.extend_from_slice(&0u32.to_be_bytes());
        let c = build_chunk(&mut non_def, ChunkType::ACTL, actl2);
        non_def.chunks.push(c);
        // Static fallback IDAT (solid white) BEFORE any fcTL!
        let c = build_chunk(
            &mut non_def,
            ChunkType::IDAT,
            encode_2x2([255, 255, 255, 255]),
        );
        non_def.chunks.push(c);
        // Frame 0: 1x1 red at (0,0), DisposeOp::Previous (must behave as Background on frame 0!)
        let c = build_chunk(&mut non_def, ChunkType::FCTL, make_fctl(0, 1, 1, 0, 0, 2, 0));
        non_def.chunks.push(c);
        let mut f0 = 1u32.to_be_bytes().to_vec();
        f0.extend_from_slice(&zlib_compress(&[0, 255, 0, 0, 255], 6).unwrap());
        let c = build_chunk(&mut non_def, ChunkType::FDAT, f0);
        non_def.chunks.push(c);
        // Frame 1: 2x2 blue at offset (1,1) (clips to (1,1) only!)
        let c = build_chunk(&mut non_def, ChunkType::FCTL, make_fctl(2, 2, 2, 1, 1, 0, 0));
        non_def.chunks.push(c);
        let mut f1 = 3u32.to_be_bytes().to_vec();
        f1.extend_from_slice(&encode_2x2([0, 0, 255, 255]));
        let c = build_chunk(&mut non_def, ChunkType::FDAT, f1);
        non_def.chunks.push(c);
        let c = build_chunk(&mut non_def, ChunkType::IEND, Vec::new());
        non_def.chunks.push(c);

        let info = parse_apng_info(&non_def).unwrap();
        assert!(!info.default_image_is_frame_0);
        let decoded = decode_apng_frames_with_options(&non_def, &PreviewOptions::default()).unwrap();
        assert_eq!(decoded.len(), 2);
        // Static white IDAT must NOT appear on animation canvas: (1,1) is transparent on frame 0!
        assert_eq!(decoded[0].image.get_pixel(0, 0), Some([255, 0, 0, 255]));
        assert_eq!(decoded[0].image.get_pixel(1, 1), Some([0, 0, 0, 0]));
        // Frame 0 Previous->Background cleared (0,0); Frame 1 drew clipped blue at (1,1)!
        assert_eq!(decoded[1].image.get_pixel(0, 0), Some([0, 0, 0, 0]));
        assert_eq!(decoded[1].image.get_pixel(1, 1), Some([0, 0, 255, 255]));
    }

    #[test]
    fn decode_apng_frames_with_options_honors_muting_gamma_and_bkgd() {
        let mut doc = generate_sample_png("bouncing_apng").unwrap();
        // Add bKGD + gAMA chunks via color_lab so we can test PreviewOptions on APNG
        crate::color_lab::set_bkgd_rgb(&mut doc, [240, 200, 160]);
        crate::color_lab::set_gamma(&mut doc, 0.85);

        let baseline = decode_apng_frames_with_options(&doc, &PreviewOptions::default()).unwrap();
        assert_eq!(baseline.len(), 8);

        // 1. Muting gAMA changes brightness
        let gama_id = doc.first_chunk(ChunkType::GAMA).unwrap().id;
        let muted_gama = decode_apng_frames_with_options(
            &doc,
            &PreviewOptions {
                disabled_chunk_ids: vec![gama_id],
                ..Default::default()
            },
        )
        .unwrap();
        assert_ne!(baseline[0].image.pixels, muted_gama[0].image.pixels);

        // 2. Applying bKGD composites transparent pixels onto [240, 200, 160]
        let with_bkgd = decode_apng_frames_with_options(
            &doc,
            &PreviewOptions {
                apply_bkgd: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_ne!(baseline[0].image.pixels, with_bkgd[0].image.pixels);
        assert!(with_bkgd[0].image.pixels.chunks_exact(4).all(|p| p[3] == 255));

        // 3. Muting a specific fcTL removes that frame from playback cleanly
        let fctl2_id = doc.chunks_of_type(ChunkType::FCTL).nth(2).unwrap().id;
        let muted_fctl = decode_apng_frames_with_options(
            &doc,
            &PreviewOptions {
                disabled_chunk_ids: vec![fctl2_id],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(muted_fctl.len(), 7);

        // 4. Muting a specific fdAT marks that frame truncated & preserves prior canvas
        let fdat1_id = doc.first_chunk(ChunkType::FDAT).unwrap().id;
        let muted_fdat = decode_apng_frames_with_options(
            &doc,
            &PreviewOptions {
                disabled_chunk_ids: vec![fdat1_id],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(muted_fdat.len(), 8);
        assert!(muted_fdat[1].truncated);
        assert!(!muted_fdat[1].warnings.is_empty());
    }
}
