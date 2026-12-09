use crate::decoder::{encode_scanlines_to_idat, FilterStrategy};
use crate::types::{ChunkType, ColorType, CoreError, IhdrInfo, PngDocument, SamplePreset};

const SAMPLE_PRESETS: [SamplePreset; 6] = [
    SamplePreset {
        id: "studio_demo",
        title_zh: "工作室几何徽章",
        title_en: "Studio Bento Emblem",
        subtitle_zh: "平滑透明通道 · sRGB · gAMA · 300 DPI · bKGD 奶油垫底",
        subtitle_en: "Smooth alpha · sRGB · gAMA · 300 DPI · warm cream bKGD",
        badge_zh: "入门推荐",
        badge_en: "Starter",
    },
    SamplePreset {
        id: "ai_artwork",
        title_zh: "落日山脉 AI 插画",
        title_en: "Sunset AI Illustration",
        subtitle_zh: "含 SD 参数、ComfyUI 工作流 JSON、tIME 与完整 EXIF 元数据",
        subtitle_en: "Includes SD parameters, ComfyUI JSON workflow, tIME & EXIF",
        badge_zh: "AI 隐私工坊",
        badge_en: "AI & Privacy",
    },
    SamplePreset {
        id: "pixel_palette",
        title_zh: "16 色像素水晶猫",
        title_en: "16-Color Pixel Crystal Cat",
        subtitle_zh: "8 位索引调色板 (PLTE) + 分级透明光晕 (tRNS)",
        subtitle_en: "8-bit Indexed PLTE palette + partial alpha glow in tRNS",
        badge_zh: "调色板实验",
        badge_en: "Palette Lab",
    },
    SamplePreset {
        id: "bouncing_apng",
        title_zh: "弹跳光球 APNG",
        title_en: "Bouncing Orb APNG",
        subtitle_zh: "8 帧流畅动画 (acTL / fcTL / fdAT)，90ms 帧间隔",
        subtitle_en: "8-frame smooth animation (acTL / fcTL / fdAT), 90ms delay",
        badge_zh: "APNG 动图",
        badge_en: "APNG",
    },
    SamplePreset {
        id: "forensics_lab",
        title_zh: "隐写与滤波取证样本",
        title_en: "Forensics & Stego Lab",
        subtitle_zh: "5 种行滤波条带 + R 通道 LSB 隐写水印 + IEND 尾部隐藏数据",
        subtitle_en: "5 filter bands + Red LSB watermark/message + hidden IEND trailer",
        badge_zh: "取证侦探",
        badge_en: "Forensics",
    },
    SamplePreset {
        id: "corrupted_demo",
        title_zh: "损坏修复演练图",
        title_en: "Corrupted PNG Repair Lab",
        subtitle_zh: "故意篡改宽高 + 归零 IHDR CRC + 异常 IEND，体验一键智能修复",
        subtitle_en: "Tampered dims + zeroed IHDR CRC + broken IEND for one-click repair",
        badge_zh: "损坏待修复",
        badge_en: "Needs Repair",
    },
];

/// Lists all built-in deterministic sample PNG presets.
pub fn list_sample_presets() -> Vec<SamplePreset> {
    SAMPLE_PRESETS.to_vec()
}

/// Generates one of the built-in sample PNG documents deterministically in memory.
pub fn generate_sample_png(id: &str) -> Result<PngDocument, CoreError> {
    match id {
        "studio_demo" => build_studio_demo(),
        "ai_artwork" => build_ai_artwork(),
        "pixel_palette" => build_pixel_palette(),
        "bouncing_apng" => build_bouncing_apng(),
        "forensics_lab" => build_forensics_lab(),
        "corrupted_demo" => build_corrupted_demo(),
        other => Err(CoreError::UnknownSamplePreset(other.to_string())),
    }
}

fn push_chunk(doc: &mut PngDocument, ct: ChunkType, data: Vec<u8>) -> Result<(), CoreError> {
    let idx = doc.chunks.len();
    doc.insert_chunk(idx, ct, data)?;
    Ok(())
}

fn make_text_chunk(keyword: &str, text: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(keyword.len() + 1 + text.len());
    out.extend_from_slice(keyword.as_bytes());
    out.push(0);
    out.extend_from_slice(text.as_bytes());
    out
}

fn make_itxt_chunk(keyword: &str, text: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(keyword.len() + 5 + text.len());
    out.extend_from_slice(keyword.as_bytes());
    out.push(0); // NUL after keyword
    out.push(0); // compression flag = 0 (uncompressed)
    out.push(0); // compression method = 0
    out.push(0); // empty language tag + NUL
    out.push(0); // empty translated keyword + NUL
    out.extend_from_slice(text.as_bytes());
    out
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t.clamp(0.0, 1.0)
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Signed distance field for an axis-aligned rounded rectangle centered at `(cx, cy)`.
#[inline]
fn sd_rounded_box(px: f32, py: f32, cx: f32, cy: f32, hx: f32, hy: f32, r: f32) -> f32 {
    let qx = (px - cx).abs() - (hx - r);
    let qy = (py - cy).abs() - (hy - r);
    let outside = qx.max(0.0).hypot(qy.max(0.0));
    let inside = qx.max(qy).min(0.0);
    outside + inside - r
}

/// Porter-Duff source-over composite in floating-point premultiplied-safe math (`[r,g,b,a]` in 0..=1).
fn blend_over(dst: [f32; 4], src: [f32; 4]) -> [f32; 4] {
    let sa = src[3].clamp(0.0, 1.0);
    let da = dst[3].clamp(0.0, 1.0);
    let out_a = sa + da * (1.0 - sa);
    if out_a <= 1e-6 {
        return [0.0, 0.0, 0.0, 0.0];
    }
    let r = (src[0] * sa + dst[0] * da * (1.0 - sa)) / out_a;
    let g = (src[1] * sa + dst[1] * da * (1.0 - sa)) / out_a;
    let b = (src[2] * sa + dst[2] * da * (1.0 - sa)) / out_a;
    [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0), out_a.clamp(0.0, 1.0)]
}

fn f32_to_rgba8(c: [f32; 4]) -> [u8; 4] {
    [
        (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
    ]
}

fn build_studio_demo() -> Result<PngDocument, CoreError> {
    let w = 256u32;
    let h = 256u32;
    let ihdr = IhdrInfo {
        width: w,
        height: h,
        bit_depth: 8,
        color_type: ColorType::Rgba,
        compression: 0,
        filter: 0,
        interlace: 0,
    };

    let mut rows = Vec::with_capacity(h as usize);
    for y in 0..h {
        let mut row = Vec::with_capacity((w as usize) * 4);
        let fy = y as f32 + 0.5;
        for x in 0..w {
            let fx = x as f32 + 0.5;
            let mut col = [0.0f32; 4];

            // Soft drop shadow behind main bento card
            let sd_shadow = sd_rounded_box(fx, fy, 128.0, 136.0, 96.0, 96.0, 34.0);
            let shadow_a = (1.0 - smoothstep(-2.0, 22.0, sd_shadow)) * 0.24;
            if shadow_a > 0.0 {
                col = blend_over(col, [0.18, 0.14, 0.22, shadow_a]);
            }

            // Main rounded bento card with warm parchment-to-peach gradient
            let sd_card = sd_rounded_box(fx, fy, 128.0, 124.0, 96.0, 96.0, 34.0);
            let card_cov = 1.0 - smoothstep(-0.75, 0.75, sd_card);
            if card_cov > 0.0 {
                let t = ((fx - 32.0) / 192.0 * 0.45 + (fy - 28.0) / 192.0 * 0.55).clamp(0.0, 1.0);
                let base_r = lerp(1.00, 0.99, t);
                let base_g = lerp(0.98, 0.92, t);
                let base_b = lerp(0.95, 0.87, t);
                col = blend_over(col, [base_r, base_g, base_b, card_cov]);

                // Top-left coral pill tile inside bento
                let sd_tl = sd_rounded_box(fx, fy, 92.0, 88.0, 44.0, 44.0, 18.0);
                let tl_cov = (1.0 - smoothstep(-0.75, 0.75, sd_tl)) * card_cov;
                if tl_cov > 0.0 {
                    let gt = ((fx - 48.0) / 88.0 + (fy - 44.0) / 88.0) * 0.5;
                    col = blend_over(
                        col,
                        [lerp(1.0, 0.96, gt), lerp(0.49, 0.34, gt), lerp(0.42, 0.48, gt), tl_cov],
                    );
                }

                // Top-right teal rounded tile
                let sd_tr = sd_rounded_box(fx, fy, 168.0, 76.0, 24.0, 32.0, 14.0);
                let tr_cov = (1.0 - smoothstep(-0.75, 0.75, sd_tr)) * card_cov;
                if tr_cov > 0.0 {
                    let gt = ((fy - 44.0) / 64.0).clamp(0.0, 1.0);
                    col = blend_over(
                        col,
                        [lerp(0.16, 0.12, gt), lerp(0.76, 0.62, gt), lerp(0.72, 0.68, gt), tr_cov],
                    );
                }

                // Bottom-left warm honey wide pill
                let sd_bl = sd_rounded_box(fx, fy, 108.0, 166.0, 60.0, 24.0, 14.0);
                let bl_cov = (1.0 - smoothstep(-0.75, 0.75, sd_bl)) * card_cov;
                if bl_cov > 0.0 {
                    let gt = ((fx - 48.0) / 120.0).clamp(0.0, 1.0);
                    col = blend_over(
                        col,
                        [lerp(0.99, 0.96, gt), lerp(0.78, 0.62, gt), lerp(0.32, 0.24, gt), bl_cov],
                    );
                }

                // Bottom-right soft indigo circle badge
                let d_br = (fx - 180.0).hypot(fy - 166.0) - 24.0;
                let br_cov = (1.0 - smoothstep(-0.75, 0.75, d_br)) * card_cov;
                if br_cov > 0.0 {
                    col = blend_over(col, [0.32, 0.42, 0.86, br_cov]);
                }

                // Translucent frosted white glass lens overlapping center
                let d_lens = (fx - 134.0).hypot(fy - 122.0) - 42.0;
                let lens_cov = (1.0 - smoothstep(-0.75, 0.75, d_lens)) * card_cov;
                if lens_cov > 0.0 {
                    col = blend_over(col, [1.0, 1.0, 1.0, lens_cov * 0.46]);
                    // Crisp inner rim highlight on lens
                    let ring = (1.0 - smoothstep(0.0, 2.2, (d_lens + 2.0).abs())) * card_cov;
                    col = blend_over(col, [1.0, 1.0, 1.0, ring * 0.75]);
                }

                // Subtle outer card border stroke
                let border = (1.0 - smoothstep(0.0, 1.8, (sd_card + 1.0).abs())) * card_cov;
                col = blend_over(col, [0.90, 0.84, 0.78, border * 0.75]);
            }

            // Floating decorative translucent orb outside top-right corner (tests alpha edges!)
            let d_dot = (fx - 224.0).hypot(fy - 40.0) - 14.0;
            let dot_cov = 1.0 - smoothstep(-0.75, 0.75, d_dot);
            if dot_cov > 0.0 {
                col = blend_over(col, [1.0, 0.45, 0.52, dot_cov * 0.72]);
            }

            row.extend_from_slice(&f32_to_rgba8(col));
        }
        rows.push(row);
    }

    let idat = encode_scanlines_to_idat(&ihdr, &rows, 6, &FilterStrategy::AdaptiveMinSum)?;

    let mut doc = PngDocument::new_empty();
    push_chunk(&mut doc, ChunkType::IHDR, ihdr.to_bytes().to_vec())?;
    push_chunk(&mut doc, ChunkType::SRGB, vec![0])?; // Perceptual
    push_chunk(&mut doc, ChunkType::GAMA, 45455u32.to_be_bytes().to_vec())?;
    // pHYs: 11811 pixels/meter (300 DPI), unit = 1 (meter)
    let mut phys = Vec::with_capacity(9);
    phys.extend_from_slice(&11811u32.to_be_bytes());
    phys.extend_from_slice(&11811u32.to_be_bytes());
    phys.push(1);
    push_chunk(&mut doc, ChunkType::PHYS, phys)?;
    // bKGD: warm cream [250, 245, 236] encoded as 3 big-endian u16 values
    push_chunk(
        &mut doc,
        ChunkType::BKGD,
        vec![0, 250, 0, 245, 0, 236],
    )?;
    push_chunk(
        &mut doc,
        ChunkType::TEXT,
        make_text_chunk("Author", "LovelyPNG Studio"),
    )?;
    push_chunk(
        &mut doc,
        ChunkType::TEXT,
        make_text_chunk("Title", "Studio Bento Emblem"),
    )?;
    push_chunk(&mut doc, ChunkType::IDAT, idat)?;
    push_chunk(&mut doc, ChunkType::IEND, Vec::new())?;
    Ok(doc)
}

fn build_ai_artwork() -> Result<PngDocument, CoreError> {
    let w = 320u32;
    let h = 240u32;
    let ihdr = IhdrInfo {
        width: w,
        height: h,
        bit_depth: 8,
        color_type: ColorType::Rgb,
        compression: 0,
        filter: 0,
        interlace: 0,
    };

    let horizon_y = 158.0f32;
    let sun_cx = 162.0f32;
    let sun_cy = 104.0f32;

    let mut rows = Vec::with_capacity(h as usize);
    for y in 0..h {
        let mut row = Vec::with_capacity((w as usize) * 3);
        let fy = y as f32 + 0.5;
        for x in 0..w {
            let fx = x as f32 + 0.5;
            let nx = fx / w as f32;

            // Sample either sky+mountains directly, or vertically reflected in lake
            let in_lake = fy > horizon_y;
            let sample_y = if in_lake {
                let dy = fy - horizon_y;
                let ripple = ((dy * 0.55).sin() * 2.4 + (fx * 0.11 + dy * 0.2).sin() * 1.1)
                    * (dy / 82.0).clamp(0.15, 1.0);
                (horizon_y - dy * 1.15 + ripple).clamp(0.0, horizon_y)
            } else {
                fy
            };

            // Warm dusk sky gradient (twilight indigo -> coral rose -> golden amber)
            let sky_t = (sample_y / horizon_y).clamp(0.0, 1.0);
            let mut r = if sky_t < 0.5 {
                lerp(0.16, 0.78, sky_t * 2.0)
            } else {
                lerp(0.78, 1.00, (sky_t - 0.5) * 2.0)
            };
            let mut g = if sky_t < 0.5 {
                lerp(0.18, 0.36, sky_t * 2.0)
            } else {
                lerp(0.36, 0.74, (sky_t - 0.5) * 2.0)
            };
            let mut b = if sky_t < 0.5 {
                lerp(0.42, 0.52, sky_t * 2.0)
            } else {
                lerp(0.52, 0.44, (sky_t - 0.5) * 2.0)
            };

            // Glowing setting sun + warm atmospheric halo
            let d_sun = (fx - sun_cx).hypot(sample_y - sun_cy);
            let halo = (-d_sun * 0.022).exp() * 0.55;
            r = (r + halo * 0.65).min(1.0);
            g = (g + halo * 0.42).min(1.0);
            b = (b + halo * 0.18).min(1.0);
            let sun_disc = 1.0 - smoothstep(28.5, 30.5, d_sun);
            if sun_disc > 0.0 {
                let sy = ((sample_y - (sun_cy - 30.0)) / 60.0).clamp(0.0, 1.0);
                r = lerp(r, 1.0, sun_disc);
                g = lerp(g, lerp(0.95, 0.66, sy), sun_disc);
                b = lerp(b, lerp(0.74, 0.32, sy), sun_disc);
            }

            // Soft stylized clouds
            let cloud_band = (-(sample_y - 62.0).powi(2) / 140.0).exp()
                * ((nx * 14.0).sin() * 0.5 + 0.5)
                * ((nx * 29.0 + 1.2).cos() * 0.5 + 0.5);
            if cloud_band > 0.25 {
                let c_a = ((cloud_band - 0.25) * 0.65).clamp(0.0, 0.45);
                r = lerp(r, 1.0, c_a);
                g = lerp(g, 0.78, c_a);
                b = lerp(b, 0.68, c_a);
            }

            // Distant misty purple mountain range
            let m1_h = 112.0
                - 26.0 * (nx * 4.7 + 0.3).sin().abs()
                - 12.0 * (nx * 11.3).cos()
                + 18.0 * (nx - 0.52).powi(2) * 3.0;
            if sample_y > m1_h {
                let edge = smoothstep(m1_h, m1_h + 1.8, sample_y);
                let depth = ((sample_y - m1_h) / 50.0).clamp(0.0, 1.0);
                r = lerp(r, lerp(0.42, 0.30, depth), edge);
                g = lerp(g, lerp(0.28, 0.22, depth), edge);
                b = lerp(b, lerp(0.50, 0.42, depth), edge);
            }

            // Mid-ground deep plum mountains framing the sun valley
            let m2_h = 128.0
                - 32.0 * ((nx - 0.14).abs() * 4.5).min(1.0)
                + 28.0 * (-((nx - 0.51) * 5.2).powi(2)).exp()
                - 11.0 * (nx * 19.0 + 0.8).sin();
            if sample_y > m2_h {
                let edge = smoothstep(m2_h, m2_h + 1.6, sample_y);
                let shade = ((sample_y - m2_h) / 40.0).clamp(0.0, 1.0);
                r = lerp(r, lerp(0.26, 0.17, shade), edge);
                g = lerp(g, lerp(0.18, 0.14, shade), edge);
                b = lerp(b, lerp(0.36, 0.28, shade), edge);
            }

            // Foreground pine silhouette ridge on left and right banks
            let tree_zig = ((fx * 0.45).sin().abs() * 4.5) + ((fx * 1.1).cos().abs() * 2.0);
            let m3_h = 152.0
                - 24.0 * (-((nx - 0.08) * 5.5).powi(2)).exp()
                - 20.0 * (-((nx - 0.92) * 5.5).powi(2)).exp()
                - tree_zig * (1.0 - (-((nx - 0.5) * 4.0).powi(2)).exp());
            if sample_y > m3_h {
                let edge = smoothstep(m3_h, m3_h + 1.4, sample_y);
                r = lerp(r, 0.11, edge);
                g = lerp(g, 0.10, edge);
                b = lerp(b, 0.18, edge);
            }

            // Water tint and golden shimmer column if below horizon
            if in_lake {
                let lake_t = ((fy - horizon_y) / (h as f32 - horizon_y)).clamp(0.0, 1.0);
                r = lerp(r * 0.86, 0.14, lake_t * 0.55);
                g = lerp(g * 0.82, 0.15, lake_t * 0.55);
                b = lerp(b * 0.92, 0.26, lake_t * 0.45);

                let sun_col_width = 16.0 + lake_t * 28.0;
                let col_dist = (fx - sun_cx).abs() / sun_col_width;
                let shimmer = (1.0 - smoothstep(0.0, 1.0, col_dist))
                    * ((fy * 0.9 + (fx * 0.08).sin() * 2.0).sin() * 0.5 + 0.5).powf(2.0);
                r = (r + shimmer * 0.48).min(1.0);
                g = (g + shimmer * 0.34).min(1.0);
                b = (b + shimmer * 0.14).min(1.0);
            }

            row.push((r.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
            row.push((g.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
            row.push((b.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        }
        rows.push(row);
    }

    let idat = encode_scanlines_to_idat(&ihdr, &rows, 6, &FilterStrategy::AdaptiveMinSum)?;

    let sd_params = "masterpiece, best quality, cozy sunset over alpine mountains, glowing golden sun, tranquil lake reflection, studio illustration\n\
Negative prompt: lowres, blurry, watermark, text, jpeg artifacts\n\
Steps: 28, Sampler: DPM++ 2M Karras, CFG scale: 7.0, Seed: 20261209, Size: 320x240, Model hash: 9a7f4c2e1b, Model: cozyStudioXL_v2";

    let comfy_prompt = r#"{"3":{"class_type":"KSampler","inputs":{"seed":20261209,"steps":28,"cfg":7.0,"sampler_name":"dpmpp_2m","scheduler":"karras","denoise":1.0,"model":["4",0],"positive":["6",0],"negative":["7",0],"latent_image":["5",0]}},"4":{"class_type":"CheckpointLoaderSimple","inputs":{"ckpt_name":"cozyStudioXL_v2.safetensors"}},"6":{"class_type":"CLIPTextEncode","inputs":{"text":"cozy sunset over alpine mountains, tranquil lake reflection, studio illustration","clip":["4",1]}},"7":{"class_type":"CLIPTextEncode","inputs":{"text":"lowres, blurry, watermark","clip":["4",1]}}}"#;

    let comfy_workflow = r#"{"last_node_id":9,"last_link_id":7,"nodes":[{"id":4,"type":"CheckpointLoaderSimple","widgets_values":["cozyStudioXL_v2.safetensors"]},{"id":6,"type":"CLIPTextEncode","widgets_values":["cozy sunset over alpine mountains, tranquil lake reflection"]},{"id":3,"type":"KSampler","widgets_values":[20261209,"fixed",28,7.0,"dpmpp_2m","karras",1.0]}],"version":0.4}"#;

    let exif_bytes = build_sample_exif();

    let mut doc = PngDocument::new_empty();
    push_chunk(&mut doc, ChunkType::IHDR, ihdr.to_bytes().to_vec())?;
    push_chunk(&mut doc, ChunkType::SRGB, vec![0])?;
    push_chunk(&mut doc, ChunkType::GAMA, 45455u32.to_be_bytes().to_vec())?;
    push_chunk(
        &mut doc,
        ChunkType::TEXT,
        make_text_chunk("parameters", sd_params),
    )?;
    push_chunk(
        &mut doc,
        ChunkType::ITXT,
        make_itxt_chunk("prompt", comfy_prompt),
    )?;
    push_chunk(
        &mut doc,
        ChunkType::ITXT,
        make_itxt_chunk("workflow", comfy_workflow),
    )?;
    push_chunk(
        &mut doc,
        ChunkType::TEXT,
        make_text_chunk("Software", "NovelAI"),
    )?;
    push_chunk(
        &mut doc,
        ChunkType::TEXT,
        make_text_chunk("Description", "Cozy studio illustration"),
    )?;
    // tIME: 2026-12-09 08:30:00 UTC
    push_chunk(
        &mut doc,
        ChunkType::TIME,
        vec![0x07, 0xEA, 12, 9, 8, 30, 0],
    )?;
    push_chunk(&mut doc, ChunkType::EXIF, exif_bytes)?;
    push_chunk(&mut doc, ChunkType::IDAT, idat)?;
    push_chunk(&mut doc, ChunkType::IEND, Vec::new())?;
    Ok(doc)
}

/// Constructs a spec-compliant Big-Endian TIFF/EXIF payload with ASCII tags.
fn build_sample_exif() -> Vec<u8> {
    let tags: [(u16, &[u8]); 5] = [
        (0x010F, b"LovelyCam Studio\0"),        // Make
        (0x0110, b"Virtual Lens X1\0"),         // Model
        (0x0131, b"LovelyPNG AI Workshop\0"),   // Software
        (0x0132, b"2026:12:09 08:30:00\0"),     // DateTime
        (0x013B, b"Studio Illustrator\0"),      // Artist
    ];

    let mut buf = Vec::new();
    // TIFF header: Big-endian ("MM"), magic 42, IFD0 offset = 8
    buf.extend_from_slice(b"MM");
    buf.extend_from_slice(&42u16.to_be_bytes());
    buf.extend_from_slice(&8u32.to_be_bytes());

    // IFD0 starts at byte 8: 2 bytes count + 12*N entries + 4 bytes next_ifd_offset
    let entry_count = tags.len() as u16;
    buf.extend_from_slice(&entry_count.to_be_bytes());
    let mut data_offset = 8u32 + 2 + (tags.len() as u32) * 12 + 4;
    let mut value_blob = Vec::new();

    for (tag_id, val) in &tags {
        buf.extend_from_slice(&tag_id.to_be_bytes());
        buf.extend_from_slice(&2u16.to_be_bytes()); // Type 2 = ASCII
        buf.extend_from_slice(&(val.len() as u32).to_be_bytes());
        if val.len() <= 4 {
            let mut inline = [0u8; 4];
            inline[..val.len()].copy_from_slice(val);
            buf.extend_from_slice(&inline);
        } else {
            buf.extend_from_slice(&data_offset.to_be_bytes());
            value_blob.extend_from_slice(val);
            if val.len() % 2 == 1 {
                value_blob.push(0); // Word-align next string
            }
            data_offset = 8u32 + 2 + (tags.len() as u32) * 12 + 4 + value_blob.len() as u32;
        }
    }

    // Next IFD offset = 0 (none)
    buf.extend_from_slice(&0u32.to_be_bytes());
    buf.extend_from_slice(&value_blob);
    buf
}

fn build_pixel_palette() -> Result<PngDocument, CoreError> {
    // 16x16 pixel-art grid rendered crisply at 16x scale => 256x256 Indexed 8-bit PNG.
    // Curated 16-color palette (indices 0..=15), every single index used on canvas!
    let palette: [[u8; 3]; 16] = [
        [248, 244, 238], // 0: transparent canvas bg (tRNS = 0)
        [136, 232, 238], // 1: outer crystal glow aura (tRNS = 72)
        [255, 174, 198], // 2: inner warm halo (tRNS = 156)
        [44, 34, 54],    // 3: deep plum pixel outline
        [255, 246, 234], // 4: cozy cream highlight fur
        [255, 214, 174], // 5: warm peach main fur
        [235, 168, 124], // 6: toasted caramel fur shade
        [255, 146, 166], // 7: rosy inner ears & cheek blush
        [72, 224, 218],  // 8: bright mint crystal facet
        [44, 178, 196],  // 9: medium teal crystal facet
        [32, 126, 166],  // 10: deep ocean crystal shade
        [255, 255, 255], // 11: crisp specular eye & crystal shine
        [255, 218, 92],  // 12: golden sparkle star
        [246, 108, 134], // 13: coral collar gem
        [156, 126, 218], // 14: soft lavender scarf accent
        [102, 82, 162],  // 15: deep violet scarf shade
    ];

    // 16x16 charming pixel-art crystal-crowned cat emblem (hex chars '0'..'f')
    #[rustfmt::skip]
    let sprite: [&str; 16] = [
        "0000011c11000000",
        "0000118b81100000",
        "00011389a3110000",
        "0011339a9331100c",
        "0113533333531100",
        "0135754445753100",
        "0235754445753200",
        "0234455555443200",
        "02353b5553b53200",
        "0235335753353200",
        "0237554445573200",
        "0123655555632100",
        "0013eefdfee31000",
        "0013efffdfe31000",
        "0001336663310000",
        "0000113331100000",
    ];

    let w = 256u32;
    let h = 256u32;
    let ihdr = IhdrInfo {
        width: w,
        height: h,
        bit_depth: 8,
        color_type: ColorType::Indexed,
        compression: 0,
        filter: 0,
        interlace: 0,
    };

    let mut rows = Vec::with_capacity(h as usize);
    for y in 0..h {
        let sy = (y / 16) as usize;
        let line = sprite[sy].as_bytes();
        let mut row = Vec::with_capacity(w as usize);
        for x in 0..w {
            let sx = (x / 16) as usize;
            let ch = line[sx];
            let idx = match ch {
                b'0'..=b'9' => ch - b'0',
                b'a'..=b'f' => 10 + (ch - b'a'),
                _ => 0,
            };
            row.push(idx);
        }
        rows.push(row);
    }

    let idat = encode_scanlines_to_idat(&ihdr, &rows, 6, &FilterStrategy::AdaptiveMinSum)?;

    let mut plte_bytes = Vec::with_capacity(palette.len() * 3);
    for rgb in &palette {
        plte_bytes.extend_from_slice(rgb);
    }

    let mut doc = PngDocument::new_empty();
    push_chunk(&mut doc, ChunkType::IHDR, ihdr.to_bytes().to_vec())?;
    push_chunk(&mut doc, ChunkType::SRGB, vec![0])?;
    push_chunk(&mut doc, ChunkType::PLTE, plte_bytes)?;
    // tRNS: idx 0 fully transparent, idx 1 soft glow (72), idx 2 warm halo (156); idx 3..15 default to 255
    push_chunk(&mut doc, ChunkType::TRNS, vec![0, 72, 156])?;
    push_chunk(&mut doc, ChunkType::BKGD, vec![0])?;
    push_chunk(
        &mut doc,
        ChunkType::TEXT,
        make_text_chunk(
            "Comment",
            "16-color Indexed PNG (PLTE + tRNS partial alpha) for LovelyPNG Palette Lab",
        ),
    )?;
    push_chunk(&mut doc, ChunkType::IDAT, idat)?;
    push_chunk(&mut doc, ChunkType::IEND, Vec::new())?;
    Ok(doc)
}

fn render_bouncing_orb_frame(frame_idx: u32, num_frames: u32, w: u32, h: u32) -> Vec<Vec<u8>> {
    let phase = (frame_idx as f32 / num_frames as f32) * std::f32::consts::TAU;
    // Smooth bounce height: 0 at ground, 1 at apex
    let bounce = (phase.sin() * 0.5 + 0.5).powf(0.8);
    let cy = lerp(170.0, 82.0, bounce);
    let cx = 128.0 + (phase * 0.5).sin() * 6.0;

    // Gentle squash near the bottom, slight stretch near mid-jump
    let squash = 1.0 + (1.0 - bounce).powi(3) * 0.18 - bounce * 0.06;
    let rx = 46.0 * squash;
    let ry = 46.0 / squash;

    let ground_y = 216.0f32;
    let shadow_rx = lerp(52.0, 26.0, bounce);
    let shadow_ry = lerp(13.0, 7.0, bounce);
    let shadow_strength = lerp(0.42, 0.16, bounce);

    let mut rows = Vec::with_capacity(h as usize);
    for y in 0..h {
        let mut row = Vec::with_capacity((w as usize) * 4);
        let fy = y as f32 + 0.5;
        for x in 0..w {
            let fx = x as f32 + 0.5;
            let mut col = [0.0f32; 4];

            // Soft elliptical ground shadow
            let sx = (fx - cx) / shadow_rx;
            let sy = (fy - ground_y) / shadow_ry;
            let s_dist = sx.hypot(sy);
            if s_dist < 1.35 {
                let s_a = (1.0 - smoothstep(0.25, 1.25, s_dist)) * shadow_strength;
                col = blend_over(col, [0.16, 0.12, 0.24, s_a]);
            }

            // Soft outer coral/gold aura glow around orb
            let glow_d = (fx - cx).hypot(fy - cy);
            if glow_d < 86.0 {
                let g_a = (1.0 - smoothstep(34.0, 86.0, glow_d)).powi(2) * (0.28 + 0.12 * bounce);
                col = blend_over(col, [1.0, 0.56, 0.42, g_a]);
            }

            // Main bouncing glossy gem-orb
            let ex = (fx - cx) / rx;
            let ey = (fy - cy) / ry;
            let e_dist = ex.hypot(ey);
            let orb_cov = 1.0 - smoothstep(0.97, 1.02, e_dist);
            if orb_cov > 0.0 {
                // 3D sphere normal shading
                let nz = (1.0 - (ex * ex + ey * ey).min(1.0)).sqrt();
                let light = (ex * -0.45 + ey * -0.55 + nz * 0.72).clamp(0.0, 1.0);
                let rim = (1.0 - nz).powf(2.4);

                // Warm coral-to-amber body gradient
                let grad = ((ey + 1.0) * 0.5).clamp(0.0, 1.0);
                let mut r = lerp(1.00, 0.92, grad) * (0.45 + 0.55 * light);
                let mut g = lerp(0.58, 0.28, grad) * (0.42 + 0.58 * light);
                let mut b = lerp(0.42, 0.48, grad) * (0.48 + 0.52 * light);

                // Warm golden rim bounce from floor
                r = (r + rim * 0.34).min(1.0);
                g = (g + rim * 0.24).min(1.0);
                b = (b + rim * 0.16).min(1.0);

                // Crisp specular highlight
                let spec_d = ((ex + 0.34) * 1.4).hypot((ey + 0.36) * 1.4);
                let spec = (1.0 - smoothstep(0.05, 0.32, spec_d)).powi(2) * 0.85;
                r = (r + spec).min(1.0);
                g = (g + spec).min(1.0);
                b = (b + spec).min(1.0);

                // Subtle diamond inner core emblem
                let core_d = (ex.abs() + ey.abs()) * 2.2;
                let core = (1.0 - smoothstep(0.42, 0.50, core_d)) * 0.32;
                r = (r + core).min(1.0);
                g = (g + core * 0.92).min(1.0);
                b = (b + core * 0.65).min(1.0);

                col = blend_over(col, [r, g, b, orb_cov]);
            }

            // Orbiting tiny sparkle stars
            for s in 0..3 {
                let ang = phase + (s as f32) * (std::f32::consts::TAU / 3.0);
                let sp_x = cx + ang.cos() * 68.0;
                let sp_y = cy + ang.sin() * 32.0 - 8.0;
                let sd = (fx - sp_x).abs() + (fy - sp_y).abs();
                if sd < 9.0 {
                    let sa = (1.0 - smoothstep(1.5, 8.5, sd)) * 0.85;
                    col = blend_over(col, [1.0, 0.94, 0.62, sa]);
                }
            }

            row.extend_from_slice(&f32_to_rgba8(col));
        }
        rows.push(row);
    }
    rows
}

struct FctlParams {
    seq: u32,
    w: u32,
    h: u32,
    x_off: u32,
    y_off: u32,
    delay_num: u16,
    delay_den: u16,
    dispose_op: u8,
    blend_op: u8,
}

fn make_fctl_bytes(p: FctlParams) -> Vec<u8> {
    let mut out = Vec::with_capacity(26);
    out.extend_from_slice(&p.seq.to_be_bytes());
    out.extend_from_slice(&p.w.to_be_bytes());
    out.extend_from_slice(&p.h.to_be_bytes());
    out.extend_from_slice(&p.x_off.to_be_bytes());
    out.extend_from_slice(&p.y_off.to_be_bytes());
    out.extend_from_slice(&p.delay_num.to_be_bytes());
    out.extend_from_slice(&p.delay_den.to_be_bytes());
    out.push(p.dispose_op);
    out.push(p.blend_op);
    out
}

fn build_bouncing_apng() -> Result<PngDocument, CoreError> {
    let w = 256u32;
    let h = 256u32;
    let num_frames = 8u32;
    let ihdr = IhdrInfo {
        width: w,
        height: h,
        bit_depth: 8,
        color_type: ColorType::Rgba,
        compression: 0,
        filter: 0,
        interlace: 0,
    };

    let mut doc = PngDocument::new_empty();
    push_chunk(&mut doc, ChunkType::IHDR, ihdr.to_bytes().to_vec())?;
    push_chunk(&mut doc, ChunkType::SRGB, vec![0])?;

    // acTL: 8 frames, 0 = infinite loop
    let mut actl = Vec::with_capacity(8);
    actl.extend_from_slice(&num_frames.to_be_bytes());
    actl.extend_from_slice(&0u32.to_be_bytes());
    push_chunk(&mut doc, ChunkType::ACTL, actl)?;

    let mut seq = 0u32;
    for frame_idx in 0..num_frames {
        let fctl = make_fctl_bytes(FctlParams {
            seq,
            w,
            h,
            x_off: 0,
            y_off: 0,
            delay_num: 90,
            delay_den: 1000,
            dispose_op: 1,
            blend_op: 0,
        });
        seq += 1;
        push_chunk(&mut doc, ChunkType::FCTL, fctl)?;

        let rows = render_bouncing_orb_frame(frame_idx, num_frames, w, h);
        let compressed = encode_scanlines_to_idat(&ihdr, &rows, 6, &FilterStrategy::AdaptiveMinSum)?;

        if frame_idx == 0 {
            push_chunk(&mut doc, ChunkType::IDAT, compressed)?;
        } else {
            let mut fdat = Vec::with_capacity(4 + compressed.len());
            fdat.extend_from_slice(&seq.to_be_bytes());
            seq += 1;
            fdat.extend_from_slice(&compressed);
            push_chunk(&mut doc, ChunkType::FDAT, fdat)?;
        }
    }

    push_chunk(
        &mut doc,
        ChunkType::TEXT,
        make_text_chunk("Comment", "8-frame APNG generated by LovelyPNG"),
    )?;
    push_chunk(&mut doc, ChunkType::IEND, Vec::new())?;
    Ok(doc)
}

/// Crisp 5x7 bitmap font helper for embedding a visible geometric watermark in Red Bit-Plane 0.
fn watermark_bitmap_pixel(x: u32, y: u32) -> bool {
    // Border frame + corner brackets in rows 28..228, cols 20..236
    let on_outer_frame = (y == 28 || y == 29 || y == 226 || y == 227) && (20..=236).contains(&x)
        || (x == 20 || x == 21 || x == 235 || x == 236) && (28..=227).contains(&y);
    if on_outer_frame {
        return true;
    }

    // Center diamond crest (rows 46..98)
    let dx = (x as i32 - 128).abs();
    let dy = (y as i32 - 72).abs();
    if dx + dy >= 18 && dx + dy <= 24 {
        return true;
    }
    if dx + dy <= 8 {
        return true;
    }

    // Bold "PNG" banner in rows 116..172 (scale 8x per glyph cell, 3 glyphs of 5x7 + spacing)
    if (116..172).contains(&y) && (44..212).contains(&x) {
        let local_y = ((y - 116) / 8) as usize; // 0..7
        let rel_x = x - 44;
        let glyph_slot = rel_x / 56; // 0='P', 1='N', 2='G'
        let in_glyph_x = rel_x % 56;
        if in_glyph_x < 40 {
            let gx = (in_glyph_x / 8) as usize; // 0..5
            const GLYPH_P: [&str; 7] = [
                "11110",
                "10001",
                "10001",
                "11110",
                "10000",
                "10000",
                "10000",
            ];
            const GLYPH_N: [&str; 7] = [
                "10001",
                "11001",
                "10101",
                "10011",
                "10001",
                "10001",
                "10001",
            ];
            const GLYPH_G: [&str; 7] = [
                "01110",
                "10001",
                "10000",
                "10111",
                "10001",
                "10001",
                "01110",
            ];
            let glyph = match glyph_slot {
                0 => &GLYPH_P,
                1 => &GLYPH_N,
                2 => &GLYPH_G,
                _ => return false,
            };
            if local_y < 7 && gx < 5 {
                return glyph[local_y].as_bytes()[gx] == b'1';
            }
        }
    }

    // Subtle horizontal barcode stripe near bottom (rows 192..204)
    if (192..204).contains(&y) && (44..212).contains(&x) {
        return (x / 6).is_multiple_of(2) ^ (x / 18).is_multiple_of(2);
    }

    false
}

fn build_forensics_lab() -> Result<PngDocument, CoreError> {
    let w = 256u32;
    let h = 256u32;
    let ihdr = IhdrInfo {
        width: w,
        height: h,
        bit_depth: 8,
        color_type: ColorType::Rgba,
        compression: 0,
        filter: 0,
        interlace: 0,
    };

    // Secret ASCII message embedded MSB-first into Red-channel Bit 0 starting at pixel (0, 0).
    let secret_msg = b"LOVELYPNG-SECRET-LSB-WATERMARK-2026\0";

    let mut rows = Vec::with_capacity(h as usize);
    let mut per_row_filters = Vec::with_capacity(h as usize);

    for y in 0..h {
        // Assign 5 distinct horizontal bands explicitly to filters 0..=4
        let filter_band = match y {
            0..=50 => 0u8,   // None
            51..=101 => 1u8, // Sub
            102..=152 => 2u8, // Up
            153..=203 => 3u8, // Average
            _ => 4u8,        // Paeth
        };
        per_row_filters.push(filter_band);

        let mut row = Vec::with_capacity((w as usize) * 4);
        let fy = y as f32 / h as f32;
        for x in 0..w {
            let fx = x as f32 / w as f32;

            // Rich laboratory card background with 5 subtle color-coded horizontal wave bands
            let wave = ((fx * std::f32::consts::TAU * 2.0 + fy * 4.0).sin() * 0.5 + 0.5) * 0.25;
            let (br, bg, bb) = match filter_band {
                0 => (0.19 + wave * 0.4, 0.26 + fx * 0.28, 0.42 + fy * 0.2),
                1 => (0.16 + fx * 0.22, 0.42 + wave * 0.35, 0.48 + fx * 0.2),
                2 => (0.28 + wave * 0.3, 0.46 + fx * 0.24, 0.34 + fx * 0.16),
                3 => (0.58 + fx * 0.24, 0.42 + wave * 0.3, 0.22 + fx * 0.18),
                _ => (0.52 + wave * 0.32, 0.26 + fx * 0.22, 0.44 + fx * 0.24),
            };

            // Add subtle concentric radar circles for visual appeal
            let dist = ((x as f32 - 128.0).hypot(y as f32 - 128.0) / 16.0).sin() * 0.04;
            let mut r = ((br + dist).clamp(0.0, 1.0) * 255.0) as u8;
            let g = ((bg + dist).clamp(0.0, 1.0) * 255.0) as u8;
            let b = ((bb + dist).clamp(0.0, 1.0) * 255.0) as u8;

            // Embed LSB steganography cleanly in Red channel Bit 0!
            let pixel_linear = (y as usize) * (w as usize) + (x as usize);
            let msg_bit_len = secret_msg.len() * 8;
            let lsb = if pixel_linear < msg_bit_len {
                let byte = secret_msg[pixel_linear / 8];
                let bit_in_byte = 7 - (pixel_linear % 8);
                (byte >> bit_in_byte) & 1
            } else if watermark_bitmap_pixel(x, y) {
                1
            } else {
                0
            };
            r = (r & 0xFE) | lsb;

            row.extend_from_slice(&[r, g, b, 255]);
        }
        rows.push(row);
    }

    let idat = encode_scanlines_to_idat(&ihdr, &rows, 6, &FilterStrategy::PerRow(per_row_filters))?;

    let mut doc = PngDocument::new_empty();
    push_chunk(&mut doc, ChunkType::IHDR, ihdr.to_bytes().to_vec())?;
    push_chunk(&mut doc, ChunkType::SRGB, vec![0])?;
    push_chunk(
        &mut doc,
        ChunkType::TEXT,
        make_text_chunk(
            "Hint",
            "Forensics Lab: Check 5 Scanline Filter bands, Red Bit-Plane 0 (LSB), and hidden payload after IEND!",
        ),
    )?;
    push_chunk(&mut doc, ChunkType::IDAT, idat)?;
    push_chunk(&mut doc, ChunkType::IEND, Vec::new())?;

    // Hidden trailing payload after IEND (starts with ZIP magic bytes PK\x03\x04)
    doc.trailing_data =
        b"PK\x03\x04LOVELYPNG_HIDDEN_TRAILER: Secret payload hidden after IEND chunk!".to_vec();

    Ok(doc)
}

/// Signed distance for a crisp heraldic shield centered at `(cx, cy)`.
fn sd_shield(px: f32, py: f32, cx: f32, cy: f32, half_w: f32, half_h: f32) -> f32 {
    let dx = (px - cx).abs();
    let dy = py - cy;
    // Upper half is a rounded rectangle, lower half tapers smoothly to a shield point.
    if dy <= 0.0 {
        sd_rounded_box(px, py, cx, cy, half_w, half_h, 24.0)
    } else {
        let t = (dy / half_h).clamp(0.0, 1.2);
        let max_x = half_w * (1.0 - t * t * 0.92).max(0.0);
        let d_side = dx - max_x;
        let d_bottom = dy - half_h;
        if d_bottom > 0.0 && d_side > 0.0 {
            d_side.hypot(d_bottom)
        } else {
            d_side.max(d_bottom)
        }
    }
}

fn build_corrupted_demo() -> Result<PngDocument, CoreError> {
    let true_w = 256u32;
    let true_h = 256u32;
    let true_ihdr = IhdrInfo {
        width: true_w,
        height: true_h,
        bit_depth: 8,
        color_type: ColorType::Rgba,
        compression: 0,
        filter: 0,
        interlace: 0,
    };

    // Crisp 256x256 emerald & gold geometric studio repair shield crest.
    let mut rows = Vec::with_capacity(true_h as usize);
    for y in 0..true_h {
        let mut row = Vec::with_capacity((true_w as usize) * 4);
        let fy = y as f32 + 0.5;
        for x in 0..true_w {
            let fx = x as f32 + 0.5;
            let mut col = [0.0f32; 4];

            // Soft drop shadow behind outer crest plate
            let sd_plate_shadow = sd_rounded_box(fx, fy, 128.0, 136.0, 102.0, 102.0, 38.0);
            let sh_a = (1.0 - smoothstep(-2.0, 20.0, sd_plate_shadow)) * 0.28;
            if sh_a > 0.0 {
                col = blend_over(col, [0.05, 0.16, 0.14, sh_a]);
            }

            // Outer warm ivory-champagne rounded frame
            let sd_plate = sd_rounded_box(fx, fy, 128.0, 126.0, 102.0, 102.0, 38.0);
            let plate_cov = 1.0 - smoothstep(-0.75, 0.75, sd_plate);
            if plate_cov > 0.0 {
                let diag = ((fx - 26.0) + (fy - 24.0)) / 408.0;
                col = blend_over(
                    col,
                    [
                        lerp(0.99, 0.94, diag),
                        lerp(0.97, 0.90, diag),
                        lerp(0.91, 0.80, diag),
                        plate_cov,
                    ],
                );

                // Subtle golden outer hairline
                let rim = (1.0 - smoothstep(0.0, 2.4, (sd_plate + 3.0).abs())) * plate_cov;
                col = blend_over(col, [0.88, 0.69, 0.26, rim * 0.85]);

                // Radiant warm sunrise rays inside top half of frame
                let angle = (fy - 122.0).atan2(fx - 128.0);
                let rays = ((angle * 12.0).cos() * 0.5 + 0.5).powi(3);
                let dist_center = (fx - 128.0).hypot(fy - 122.0);
                let ray_a = (1.0 - smoothstep(30.0, 108.0, dist_center)) * rays * 0.22 * plate_cov;
                if ray_a > 0.0 {
                    col = blend_over(col, [0.98, 0.76, 0.24, ray_a]);
                }

                // Emerald faceted heraldic shield in center
                let sd_sh = sd_shield(fx, fy, 128.0, 122.0, 68.0, 76.0);
                let sh_cov = (1.0 - smoothstep(-0.75, 0.75, sd_sh)) * plate_cov;
                if sh_cov > 0.0 {
                    let ny = ((fy - 46.0) / 152.0).clamp(0.0, 1.0);
                    let right_facet = if fx >= 128.0 { 1.0 } else { 0.0 };
                    let base_r = lerp(0.06, 0.03, ny) + right_facet * 0.02;
                    let base_g = lerp(0.56, 0.36, ny) - right_facet * 0.06;
                    let base_b = lerp(0.46, 0.34, ny) - right_facet * 0.03;
                    col = blend_over(col, [base_r, base_g, base_b, sh_cov]);

                    // Inner mint/gold chevron stripes across the shield
                    let chevron_y = 128.0 + (fx - 128.0).abs() * 0.55;
                    let stripe1 = (1.0 - smoothstep(0.0, 5.5, (fy - chevron_y + 18.0).abs())) * sh_cov;
                    let stripe2 = (1.0 - smoothstep(0.0, 4.0, (fy - chevron_y - 2.0).abs())) * sh_cov;
                    col = blend_over(col, [0.22, 0.84, 0.68, stripe1 * 0.45]);
                    col = blend_over(col, [0.99, 0.82, 0.34, stripe2 * 0.65]);

                    // Golden shield border stroke
                    let sh_border = (1.0 - smoothstep(0.0, 3.2, (sd_sh + 2.5).abs())) * sh_cov;
                    col = blend_over(col, [0.98, 0.78, 0.28, sh_border * 0.95]);
                }

                // Luminous gold four-point repair star / diamond emblem at shield center
                let d_sun = (fx - 128.0).hypot(fy - 108.0) - 22.0;
                let sun_cov = (1.0 - smoothstep(-0.75, 0.75, d_sun)) * plate_cov;
                if sun_cov > 0.0 {
                    let sy = ((fy - 86.0) / 44.0).clamp(0.0, 1.0);
                    col = blend_over(
                        col,
                        [
                            lerp(1.0, 0.96, sy),
                            lerp(0.92, 0.66, sy),
                            lerp(0.52, 0.16, sy),
                            sun_cov,
                        ],
                    );
                }

                // Crisp white inner sparkle diamond
                let star_d = (fx - 128.0).abs().powf(0.65) + (fy - 108.0).abs().powf(0.65);
                let star_cov = (1.0 - smoothstep(5.2, 6.2, star_d)) * plate_cov;
                if star_cov > 0.0 {
                    col = blend_over(col, [1.0, 0.99, 0.94, star_cov]);
                }

                // Crisp checkmark ribbon bar below the sun
                let d_bar = sd_rounded_box(fx, fy, 128.0, 152.0, 26.0, 7.0, 4.0);
                let bar_cov = (1.0 - smoothstep(-0.75, 0.75, d_bar)) * plate_cov;
                if bar_cov > 0.0 {
                    col = blend_over(col, [0.99, 0.96, 0.88, bar_cov * 0.95]);
                }
            }

            row.extend_from_slice(&f32_to_rgba8(col));
        }
        rows.push(row);
    }

    let idat = encode_scanlines_to_idat(&true_ihdr, &rows, 6, &FilterStrategy::AdaptiveMinSum)?;

    let mut doc = PngDocument::new_empty();
    push_chunk(&mut doc, ChunkType::IHDR, true_ihdr.to_bytes().to_vec())?;
    push_chunk(&mut doc, ChunkType::SRGB, vec![0])?;
    push_chunk(&mut doc, ChunkType::GAMA, 45455u32.to_be_bytes().to_vec())?;
    push_chunk(
        &mut doc,
        ChunkType::TEXT,
        make_text_chunk(
            "RepairLab",
            "Intentionally damaged demo: IHDR width tampered 256->144, IHDR CRC zeroed, IEND lowercased to iend.",
        ),
    )?;
    push_chunk(&mut doc, ChunkType::IDAT, idat)?;
    push_chunk(&mut doc, ChunkType::IEND, Vec::new())?;

    // Intentional defect 1: Tamper IHDR width from 256 to 144 (matching real-world 芙.png!).
    let ihdr_id = doc.chunks[0].id;
    let mut tampered_ihdr = true_ihdr;
    tampered_ihdr.width = 144;
    doc.replace_chunk_data(ihdr_id, tampered_ihdr.to_bytes().to_vec(), false)?;

    // Intentional defect 2: Zero out IHDR CRC to 0x00000000 (defeating naive CRC brute-force).
    doc.set_chunk_crc(ihdr_id, 0x0000_0000)?;

    // Intentional defect 3: Corrupt IEND chunk name casing to lowercase `iend`.
    if let Some(iend_chunk) = doc.chunks.last_mut() {
        iend_chunk.chunk_type = ChunkType(*b"iend");
        iend_chunk.crc_valid = false;
    }

    Ok(doc)
}
