use image::codecs::jpeg::JpegEncoder;
use image::ExtendedColorType;
use lovely_png_core::metadata::{make_itxt_chunk, make_text_chunk, make_time_chunk};
use lovely_png_core::{
    analyze_authenticity_generic, analyze_authenticity_png, build_per_model_ensemble_entry,
    build_png_document_from_rgba, compute_crc, decode_document, export_authenticity_report_html,
    export_authenticity_report_json, fuse_authenticity_ensemble, fuse_authenticity_neural,
    parse_timestamp_to_epoch_secs, refresh_authenticity_ela, render_ela_overlay,
    render_neural_local_overlay, sha256, summarize_neural_ensemble, AiVerdict, AuthenticityVerdict,
    C2paHashStatus, CborValue, ChunkType, ContradictionSeverity, DetectedFaceRegion,
    DetectedFileFormat, EnsembleRecommendationKind, EvidenceTier, FileContextHint,
    ImageSourceFormat, ModelSpecialty, NeuralModelResult, NeuralTileScore, PillarStatus,
    PngDocument, PreviewOptions, ProvenanceStageKind, RgbaImageBuffer, ThreeClassProbs,
    DEFAULT_ELA_QUALITY, DEFAULT_ELA_SCALE, PNG_SIGNATURE,
};

// ---------------------------------------------------------------------------
// Fixture Builders
// ---------------------------------------------------------------------------

fn make_textured_rgba(width: u32, height: u32, seed: u32) -> RgbaImageBuffer {
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    let mut rng = seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    for y in 0..height {
        for x in 0..width {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let n = ((rng >> 24) as i32) - 128;
            let wave_r = ((x as f32 * 0.11 + y as f32 * 0.05).sin() * 55.0) as i32;
            let wave_g = ((x as f32 * 0.07 - y as f32 * 0.13).cos() * 50.0) as i32;
            let wave_b = (((x + y) as f32 * 0.09).sin() * 48.0) as i32;
            let r = (128 + wave_r + n / 6).clamp(0, 255) as u8;
            let g = (124 + wave_g + n / 6).clamp(0, 255) as u8;
            let b = (132 + wave_b + n / 6).clamp(0, 255) as u8;
            pixels.extend_from_slice(&[r, g, b, 255]);
        }
    }
    RgbaImageBuffer {
        width,
        height,
        pixels,
    }
}

fn encode_rgba_as_jpeg(img: &RgbaImageBuffer, quality: u8) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((img.width * img.height * 3) as usize);
    for px in img.pixels.chunks_exact(4) {
        rgb.push(px[0]);
        rgb.push(px[1]);
        rgb.push(px[2]);
    }
    let mut out = Vec::new();
    let mut enc = JpegEncoder::new_with_quality(&mut out, quality);
    enc.encode(&rgb, img.width, img.height, ExtendedColorType::Rgb8)
        .expect("JPEG encode");
    out
}

/// Builds a Little-Endian TIFF/EXIF payload with IFD0 (Make, Model, Software, DateTime, ExifIFD),
/// ExifIFD (DateTimeOriginal, PixelXDimension, PixelYDimension), and optional IFD1 JPEG thumbnail.
#[allow(clippy::too_many_arguments)]
fn build_exif_tiff_le(
    make: Option<&str>,
    model: Option<&str>,
    software: Option<&str>,
    modify_date: Option<&str>,
    original_date: Option<&str>,
    pixel_dims: Option<(u32, u32)>,
    thumb_jpeg: Option<&[u8]>,
) -> Vec<u8> {
    // Helper to encode a string tag (NUL-terminated ASCII)
    let mut data_pool = Vec::<u8>::new();
    let mut ifd0_entries = Vec::<(u16, u16, u32, [u8; 4])>::new();
    let mut exif_entries = Vec::<(u16, u16, u32, [u8; 4])>::new();

    // Reserve header(8) + IFD0 + ExifIFD + IFD1; place variable payloads after a fixed base offset.
    const DATA_BASE: u32 = 512;

    let mut alloc_ascii = |s: &str| -> (u32, [u8; 4]) {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        let count = bytes.len() as u32;
        if bytes.len() <= 4 {
            let mut inline = [0u8; 4];
            inline[..bytes.len()].copy_from_slice(&bytes);
            (count, inline)
        } else {
            let off = DATA_BASE + data_pool.len() as u32;
            data_pool.extend_from_slice(&bytes);
            if data_pool.len() % 2 == 1 {
                data_pool.push(0);
            }
            (count, off.to_le_bytes())
        }
    };

    if let Some(v) = make {
        let (cnt, val) = alloc_ascii(v);
        ifd0_entries.push((0x010F, 2, cnt, val));
    }
    if let Some(v) = model {
        let (cnt, val) = alloc_ascii(v);
        ifd0_entries.push((0x0110, 2, cnt, val));
    }
    if let Some(v) = software {
        let (cnt, val) = alloc_ascii(v);
        ifd0_entries.push((0x0131, 2, cnt, val));
    }
    if let Some(v) = modify_date {
        let (cnt, val) = alloc_ascii(v);
        ifd0_entries.push((0x0132, 2, cnt, val));
    }

    if let Some(v) = original_date {
        let (cnt, val) = alloc_ascii(v);
        exif_entries.push((0x9003, 2, cnt, val));
    }
    if let Some((w, h)) = pixel_dims {
        exif_entries.push((0xA002, 4, 1, w.to_le_bytes()));
        exif_entries.push((0xA003, 4, 1, h.to_le_bytes()));
    }

    let exif_ifd_offset: u32 = 192;
    let ifd1_offset: u32 = if thumb_jpeg.is_some() { 352 } else { 0 };
    if !exif_entries.is_empty() {
        ifd0_entries.push((0x8769, 4, 1, exif_ifd_offset.to_le_bytes()));
    }
    ifd0_entries.sort_by_key(|e| e.0);
    exif_entries.sort_by_key(|e| e.0);

    let mut ifd1_entries = Vec::<(u16, u16, u32, [u8; 4])>::new();
    if let Some(thumb) = thumb_jpeg {
        let off = DATA_BASE + data_pool.len() as u32;
        data_pool.extend_from_slice(thumb);
        if data_pool.len() % 2 == 1 {
            data_pool.push(0);
        }
        ifd1_entries.push((0x0201, 4, 1, off.to_le_bytes()));
        ifd1_entries.push((0x0202, 4, 1, (thumb.len() as u32).to_le_bytes()));
    }

    let total_len = DATA_BASE as usize + data_pool.len();
    let mut buf = vec![0u8; total_len];
    // TIFF LE header
    buf[0..2].copy_from_slice(b"II");
    buf[2..4].copy_from_slice(&42u16.to_le_bytes());
    buf[4..8].copy_from_slice(&8u32.to_le_bytes());

    let write_ifd = |buf: &mut [u8],
                     off: usize,
                     entries: &[(u16, u16, u32, [u8; 4])],
                     next_ifd: u32| {
        buf[off..off + 2].copy_from_slice(&(entries.len() as u16).to_le_bytes());
        let mut p = off + 2;
        for &(tag, ty, cnt, val) in entries {
            buf[p..p + 2].copy_from_slice(&tag.to_le_bytes());
            buf[p + 2..p + 4].copy_from_slice(&ty.to_le_bytes());
            buf[p + 4..p + 8].copy_from_slice(&cnt.to_le_bytes());
            buf[p + 8..p + 12].copy_from_slice(&val);
            p += 12;
        }
        buf[p..p + 4].copy_from_slice(&next_ifd.to_le_bytes());
    };

    write_ifd(&mut buf, 8, &ifd0_entries, ifd1_offset);
    if !exif_entries.is_empty() {
        write_ifd(&mut buf, exif_ifd_offset as usize, &exif_entries, 0);
    }
    if !ifd1_entries.is_empty() {
        write_ifd(&mut buf, ifd1_offset as usize, &ifd1_entries, 0);
    }
    buf[DATA_BASE as usize..].copy_from_slice(&data_pool);
    buf
}

fn inject_jpeg_app_segment(jpeg: &[u8], marker: u8, payload: &[u8]) -> Vec<u8> {
    assert!(jpeg.len() >= 2 && jpeg[0] == 0xFF && jpeg[1] == 0xD8);
    let mut out = Vec::with_capacity(jpeg.len() + payload.len() + 4);
    out.extend_from_slice(&jpeg[..2]);
    out.push(0xFF);
    out.push(marker);
    out.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(payload);
    out.extend_from_slice(&jpeg[2..]);
    out
}

fn make_png_chunk_with_crc(ctype: [u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + data.len());
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(&ctype);
    out.extend_from_slice(data);
    let crc = compute_crc(&ctype, data);
    out.extend_from_slice(&crc.to_be_bytes());
    out
}

// Minimal CBOR / JUMBF / X.509 helpers for Scenario 2
fn cbor_enc_head(out: &mut Vec<u8>, major: u8, val: u64) {
    let m = major << 5;
    if val < 24 {
        out.push(m | (val as u8));
    } else if val <= 0xFF {
        out.push(m | 24);
        out.push(val as u8);
    } else if val <= 0xFFFF {
        out.push(m | 25);
        out.extend_from_slice(&(val as u16).to_be_bytes());
    } else {
        out.push(m | 26);
        out.extend_from_slice(&(val as u32).to_be_bytes());
    }
}

fn cbor_encode(v: &CborValue) -> Vec<u8> {
    let mut out = Vec::new();
    cbor_encode_into(v, &mut out);
    out
}

fn cbor_encode_into(v: &CborValue, out: &mut Vec<u8>) {
    match v {
        CborValue::Unsigned(u) => cbor_enc_head(out, 0, *u),
        CborValue::Negative(n) => cbor_enc_head(out, 1, (-1 - *n) as u64),
        CborValue::Bytes(b) => {
            cbor_enc_head(out, 2, b.len() as u64);
            out.extend_from_slice(b);
        }
        CborValue::Text(s) => {
            cbor_enc_head(out, 3, s.len() as u64);
            out.extend_from_slice(s.as_bytes());
        }
        CborValue::Array(items) => {
            cbor_enc_head(out, 4, items.len() as u64);
            for item in items {
                cbor_encode_into(item, out);
            }
        }
        CborValue::Map(pairs) => {
            cbor_enc_head(out, 5, pairs.len() as u64);
            for (k, val) in pairs {
                cbor_encode_into(k, out);
                cbor_encode_into(val, out);
            }
        }
        CborValue::Tag(tag, inner) => {
            cbor_enc_head(out, 6, *tag);
            cbor_encode_into(inner, out);
        }
        CborValue::Bool(b) => out.push(if *b { 0xF5 } else { 0xF4 }),
        CborValue::Null | CborValue::Float(_) => out.push(0xF6),
    }
}

fn make_box(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + payload.len());
    out.extend_from_slice(&((8 + payload.len()) as u32).to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(payload);
    out
}

fn make_jumb(uuid: [u8; 16], label: Option<&str>, children: &[Vec<u8>]) -> Vec<u8> {
    let mut jumd_payload = Vec::new();
    jumd_payload.extend_from_slice(&uuid);
    let mut toggles = 0x01u8;
    if label.is_some() {
        toggles |= 0x02;
    }
    jumd_payload.push(toggles);
    if let Some(l) = label {
        jumd_payload.extend_from_slice(l.as_bytes());
        jumd_payload.push(0);
    }
    let mut inner = make_box(b"jumd", &jumd_payload);
    for c in children {
        inner.extend_from_slice(c);
    }
    make_box(b"jumb", &inner)
}

fn make_der_tlv(tag: u8, content: &[u8]) -> Vec<u8> {
    let mut out = vec![tag];
    if content.len() < 128 {
        out.push(content.len() as u8);
    } else if content.len() <= 0xFF {
        out.push(0x81);
        out.push(content.len() as u8);
    } else {
        out.push(0x82);
        out.extend_from_slice(&(content.len() as u16).to_be_bytes());
    }
    out.extend_from_slice(content);
    out
}

fn make_synthetic_x509_der(subject_cn: &str, issuer_org: &str) -> Vec<u8> {
    let rdn = |oid: &[u8], val: &str| -> Vec<u8> {
        let mut seq_body = make_der_tlv(0x06, oid);
        seq_body.extend_from_slice(&make_der_tlv(0x0C, val.as_bytes()));
        make_der_tlv(0x31, &make_der_tlv(0x30, &seq_body))
    };
    let mut issuer_body = rdn(&[0x55, 0x04, 0x0A], issuer_org);
    issuer_body.extend_from_slice(&rdn(&[0x55, 0x04, 0x03], "C2PA Root CA"));
    let issuer = make_der_tlv(0x30, &issuer_body);

    let mut subject_body = rdn(&[0x55, 0x04, 0x0A], "LovelyStudio");
    subject_body.extend_from_slice(&rdn(&[0x55, 0x04, 0x03], subject_cn));
    let subject = make_der_tlv(0x30, &subject_body);

    let mut val_body = make_der_tlv(0x17, b"260101000000Z");
    val_body.extend_from_slice(&make_der_tlv(0x18, b"20301231235959Z"));
    let validity = make_der_tlv(0x30, &val_body);

    let version = make_der_tlv(0xA0, &make_der_tlv(0x02, &[2]));
    let serial = make_der_tlv(0x02, &[0x01, 0x02]);
    let sig_alg = make_der_tlv(0x30, &make_der_tlv(0x06, &[0x2A, 0x86, 0x48]));

    let mut tbs_body = Vec::new();
    tbs_body.extend_from_slice(&version);
    tbs_body.extend_from_slice(&serial);
    tbs_body.extend_from_slice(&sig_alg);
    tbs_body.extend_from_slice(&issuer);
    tbs_body.extend_from_slice(&validity);
    tbs_body.extend_from_slice(&subject);
    let tbs = make_der_tlv(0x30, &tbs_body);

    let mut cert_body = tbs;
    cert_body.extend_from_slice(&sig_alg);
    cert_body.extend_from_slice(&make_der_tlv(0x03, &[0x00, 0xAA, 0xBB]));
    make_der_tlv(0x30, &cert_body)
}

fn build_c2pa_store_bytes(expected_hash: &[u8], exclusions: &[(u64, u64)]) -> Vec<u8> {
    const UUID_STORE: [u8; 16] = [
        0x63, 0x32, 0x70, 0x61, 0x00, 0x11, 0x00, 0x10, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B,
        0x71,
    ];
    const UUID_MANIFEST: [u8; 16] = [
        0x63, 0x32, 0x6D, 0x61, 0x00, 0x11, 0x00, 0x10, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B,
        0x71,
    ];
    const UUID_ASSERTIONS: [u8; 16] = [
        0x63, 0x32, 0x61, 0x73, 0x00, 0x11, 0x00, 0x10, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B,
        0x71,
    ];
    const UUID_CLAIM: [u8; 16] = [
        0x63, 0x32, 0x63, 0x6C, 0x00, 0x11, 0x00, 0x10, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B,
        0x71,
    ];
    const UUID_SIG: [u8; 16] = [
        0x63, 0x32, 0x63, 0x73, 0x00, 0x11, 0x00, 0x10, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B,
        0x71,
    ];
    const UUID_CBOR: [u8; 16] = [
        0x63, 0x62, 0x6F, 0x72, 0x00, 0x11, 0x00, 0x10, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B,
        0x71,
    ];

    let actions_cbor = CborValue::Map(vec![(
        CborValue::Text("actions".to_owned()),
        CborValue::Array(vec![
            CborValue::Map(vec![
                (
                    CborValue::Text("action".to_owned()),
                    CborValue::Text("c2pa.created".to_owned()),
                ),
                (
                    CborValue::Text("when".to_owned()),
                    CborValue::Text("2026-05-01T10:00:00Z".to_owned()),
                ),
                (
                    CborValue::Text("softwareAgent".to_owned()),
                    CborValue::Text("Leica Content Credentials Camera".to_owned()),
                ),
                (
                    CborValue::Text("digitalSourceType".to_owned()),
                    CborValue::Text(
                        "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture".to_owned(),
                    ),
                ),
            ]),
            CborValue::Map(vec![
                (
                    CborValue::Text("action".to_owned()),
                    CborValue::Text("c2pa.color_adjustments".to_owned()),
                ),
                (
                    CborValue::Text("when".to_owned()),
                    CborValue::Text("2026-05-01T12:15:00Z".to_owned()),
                ),
                (
                    CborValue::Text("softwareAgent".to_owned()),
                    CborValue::Text("Adobe Lightroom 7.4".to_owned()),
                ),
            ]),
        ]),
    )]);
    let actions_box = make_jumb(
        UUID_CBOR,
        Some("c2pa.actions.v2"),
        &[make_box(b"cbor", &cbor_encode(&actions_cbor))],
    );

    let ing_cbor = CborValue::Map(vec![
        (
            CborValue::Text("dc:title".to_owned()),
            CborValue::Text("RAW_0042.dng".to_owned()),
        ),
        (
            CborValue::Text("dc:format".to_owned()),
            CborValue::Text("image/x-adobe-dng".to_owned()),
        ),
        (
            CborValue::Text("relationship".to_owned()),
            CborValue::Text("parentOf".to_owned()),
        ),
    ]);
    let ing_box = make_jumb(
        UUID_CBOR,
        Some("c2pa.ingredient.v2"),
        &[make_box(b"cbor", &cbor_encode(&ing_cbor))],
    );

    let excl_arr: Vec<CborValue> = exclusions
        .iter()
        .map(|&(start, length)| {
            CborValue::Map(vec![
                (CborValue::Text("start".to_owned()), CborValue::Unsigned(start)),
                (CborValue::Text("length".to_owned()), CborValue::Unsigned(length)),
            ])
        })
        .collect();
    let hash_cbor = CborValue::Map(vec![
        (
            CborValue::Text("alg".to_owned()),
            CborValue::Text("sha256".to_owned()),
        ),
        (
            CborValue::Text("exclusions".to_owned()),
            CborValue::Array(excl_arr),
        ),
        (
            CborValue::Text("hash".to_owned()),
            CborValue::Bytes(expected_hash.to_vec()),
        ),
        (
            CborValue::Text("pad".to_owned()),
            CborValue::Bytes(vec![0u8; 8]),
        ),
    ]);
    let hash_box = make_jumb(
        UUID_CBOR,
        Some("c2pa.hash.data"),
        &[make_box(b"cbor", &cbor_encode(&hash_cbor))],
    );

    let assertions_box = make_jumb(
        UUID_ASSERTIONS,
        Some("c2pa.assertions"),
        &[actions_box, ing_box, hash_box],
    );

    let claim_cbor = CborValue::Map(vec![
        (
            CborValue::Text("claim_generator".to_owned()),
            CborValue::Text("Adobe_Photoshop/25.9".to_owned()),
        ),
        (
            CborValue::Text("dc:title".to_owned()),
            CborValue::Text("signed_capture.png".to_owned()),
        ),
        (
            CborValue::Text("dc:format".to_owned()),
            CborValue::Text("image/png".to_owned()),
        ),
        (
            CborValue::Text("alg".to_owned()),
            CborValue::Text("sha256".to_owned()),
        ),
    ]);
    let claim_box = make_jumb(
        UUID_CLAIM,
        Some("c2pa.claim"),
        &[make_box(b"cbor", &cbor_encode(&claim_cbor))],
    );

    let cert_der = make_synthetic_x509_der("Verified Studio Signer", "Adobe Trust CA");
    let protected_hdr = cbor_encode(&CborValue::Map(vec![
        (CborValue::Unsigned(1), CborValue::Negative(-7)), // ES256
        (
            CborValue::Unsigned(33),
            CborValue::Array(vec![CborValue::Bytes(cert_der)]),
        ),
    ]));
    let cose_sign1 = CborValue::Tag(
        18,
        Box::new(CborValue::Array(vec![
            CborValue::Bytes(protected_hdr),
            CborValue::Map(vec![]),
            CborValue::Null,
            CborValue::Bytes(vec![0xDE, 0xAD, 0xBE, 0xEF]),
        ])),
    );
    let sig_box = make_jumb(
        UUID_SIG,
        Some("c2pa.signature"),
        &[make_box(b"cbor", &cbor_encode(&cose_sign1))],
    );

    let manifest_box = make_jumb(
        UUID_MANIFEST,
        Some("urn:uuid:11111111-2222-3333-4444-555555555555"),
        &[assertions_box, claim_box, sig_box],
    );

    make_jumb(UUID_STORE, Some("c2pa"), &[manifest_box])
}

// ---------------------------------------------------------------------------
// Scenario 1: Spoofed .png containing real JPEG + EXIF Camera + Photoshop
//             + Mismatched IFD1 Thumbnail + Dimension Mismatch + HTML XSS Safety
// ---------------------------------------------------------------------------

#[test]
fn scenario_1_spoofed_jpeg_as_png_with_thumbnail_mismatch_and_xss_safe_export() {
    let main_rgba = make_textured_rgba(128, 128, 42);
    let base_jpeg = encode_rgba_as_jpeg(&main_rgba, 88);

    // Build a visually distinct 64x64 thumbnail (high-contrast diagonal stripes)
    let mut thumb_pixels = Vec::with_capacity(64 * 64 * 4);
    for y in 0..64u32 {
        for x in 0..64u32 {
            let bright = ((x + y) / 6) % 2 == 0;
            if bright {
                thumb_pixels.extend_from_slice(&[245, 30, 30, 255]);
            } else {
                thumb_pixels.extend_from_slice(&[10, 240, 220, 255]);
            }
        }
    }
    let thumb_rgba = RgbaImageBuffer {
        width: 64,
        height: 64,
        pixels: thumb_pixels,
    };
    let thumb_jpeg = encode_rgba_as_jpeg(&thumb_rgba, 80);

    // Inject EXIF claiming Canon EOS R5 + Photoshop XSS payload + mismatched dims + mismatched IFD1 thumb
    let exif_tiff = build_exif_tiff_le(
        Some("Canon"),
        Some("Canon EOS R5"),
        Some("Adobe Photoshop 25.0 <script>alert(1)</script>"),
        Some("2025:06:15 14:30:00"),
        Some("2025:06:15 10:00:00"),
        Some((4096, 2730)),
        Some(&thumb_jpeg),
    );
    let mut app1 = b"Exif\0\0".to_vec();
    app1.extend_from_slice(&exif_tiff);
    let spoofed_bytes = inject_jpeg_app_segment(&base_jpeg, 0xE1, &app1);

    let file_ctx = FileContextHint {
        file_name: Some("vacation_<img onerror=alert(1)>.png".to_owned()),
        file_size: Some(spoofed_bytes.len() as u64),
        os_created_utc: Some("2025-06-15T15:00:00Z".to_owned()),
        os_modified_utc: Some("2025-06-15T15:05:00Z".to_owned()),
    };

    let mut report = analyze_authenticity_generic(
        &spoofed_bytes,
        &main_rgba,
        ImageSourceFormat::Png,
        file_ctx,
        DEFAULT_ELA_QUALITY,
        DEFAULT_ELA_SCALE,
    );

    // Pillar 1: Magic spoofing detected
    assert_eq!(report.container.magic.detected_format, DetectedFileFormat::Jpeg);
    assert!(report.container.magic.spoofing_detected);
    assert_eq!(report.pillars.len(), 8);
    let expected_ids = [
        "magic_format",
        "metadata_codec",
        "ai_watermark",
        "c2pa_iptc",
        "local_tamper",
        "timeline_path",
        "cross_check",
        "provenance_chain",
    ];
    for (p, id) in report.pillars.iter().zip(expected_ids.iter()) {
        assert_eq!(p.id, *id);
    }
    assert_eq!(report.pillars[0].status, PillarStatus::Alert);

    // Pillar 5: EXIF IFD1 thumbnail mismatch
    let thumb_rep = report
        .exif_thumbnail
        .as_ref()
        .expect("IFD1 thumbnail should be extracted and compared");
    assert!(thumb_rep.mismatch_detected);

    // Pillar 7: Contradictions
    let ids: Vec<&str> = report.contradictions.iter().map(|c| c.id.as_str()).collect();
    assert!(ids.contains(&"MAGIC_EXTENSION_SPOOFING"), "ids={ids:?}");
    assert!(ids.contains(&"EXIF_THUMBNAIL_MISMATCH"), "ids={ids:?}");
    assert!(ids.contains(&"CAMERA_EXIF_VS_EDITOR_OR_CODEC"), "ids={ids:?}");
    assert!(ids.contains(&"EXIF_DIMENSIONS_MISMATCH"), "ids={ids:?}");
    assert_eq!(report.verdict, AuthenticityVerdict::TamperedOrContradictory);

    // Live ELA refresh
    refresh_authenticity_ela(&mut report, &main_rgba, 75, 22.0);
    assert_eq!(report.ela.quality, 75);
    assert!((report.ela.scale - 22.0).abs() < 1e-4);

    // Compact JSON export (valid JSON & omits raw RGBA pixel vecs)
    let json_str = export_authenticity_report_json(&report).expect("JSON export");
    let parsed: serde_json::Value = serde_json::from_str(&json_str).expect("valid JSON");
    assert_eq!(parsed["schema_version"], "lovelypng.authenticity.v1");
    assert!(parsed["exif_thumbnail"].get("thumbnail_rgba").is_none());
    assert!(parsed["exif_thumbnail"]["mismatch_detected"] == true);

    // Standalone HTML5 export with previews & strict XSS escaping
    let ela_overlay = render_ela_overlay(&main_rgba, 75, 22.0);
    let html = export_authenticity_report_html(&report, Some(&main_rgba), Some(&ela_overlay));
    assert!(html.starts_with("<!DOCTYPE html>"));
    assert!(html.contains("<svg "));
    assert!(html.contains("data:image/png;base64,"));
    assert!(!html.contains("<script>alert(1)</script>"));
    assert!(!html.contains("<img onerror=alert(1)>"));
    assert!(html.contains("&lt;script&gt;alert(1)&lt;/script&gt;"));
    assert!(html.contains("&lt;img onerror=alert(1)&gt;"));
}

// ---------------------------------------------------------------------------
// Scenario 2: C2PA-Signed PNG (Valid Hash -> Verified; Flip 1 Byte in IDAT -> Tampered)
// ---------------------------------------------------------------------------

#[test]
fn scenario_2_c2pa_signed_png_verified_then_one_byte_tamper_breaks_hash() {
    let rgba = make_textured_rgba(96, 96, 7);
    let base_doc = build_png_document_from_rgba(rgba.width, rgba.height, &rgba.pixels, 6, None)
        .expect("build base PNG");

    let ihdr_chunk = base_doc.first_chunk(ChunkType::IHDR).unwrap();
    let idat_chunk = base_doc.first_chunk(ChunkType::IDAT).unwrap();
    let iend_chunk = base_doc.first_chunk(ChunkType::IEND).unwrap();

    let ihdr_bytes = make_png_chunk_with_crc(*b"IHDR", &ihdr_chunk.data);
    let idat_bytes = make_png_chunk_with_crc(*b"IDAT", &idat_chunk.data);
    let iend_bytes = make_png_chunk_with_crc(*b"IEND", &iend_chunk.data);

    // First pass: build placeholder store to determine exact excluded byte range of the caBX chunk
    let cabx_start = (PNG_SIGNATURE.len() + ihdr_bytes.len()) as u64;
    let placeholder_store = build_c2pa_store_bytes(&[0u8; 32], &[(cabx_start, 2000)]);
    let cabx_len = (12 + placeholder_store.len()) as u64;

    // Second pass: rebuild with exact (cabx_start, cabx_len) to stabilize length, then compute SHA-256
    let sized_store = build_c2pa_store_bytes(&[0u8; 32], &[(cabx_start, cabx_len)]);
    let final_cabx_len = (12 + sized_store.len()) as u64;

    let mut hashed_input = Vec::new();
    hashed_input.extend_from_slice(&PNG_SIGNATURE);
    hashed_input.extend_from_slice(&ihdr_bytes);
    hashed_input.extend_from_slice(&idat_bytes);
    hashed_input.extend_from_slice(&iend_bytes);
    let expected_digest = sha256(&hashed_input);

    let final_store = build_c2pa_store_bytes(&expected_digest, &[(cabx_start, final_cabx_len)]);
    assert_eq!((12 + final_store.len()) as u64, final_cabx_len);
    let cabx_chunk_bytes = make_png_chunk_with_crc(*b"caBX", &final_store);

    let mut signed_png_bytes = Vec::new();
    signed_png_bytes.extend_from_slice(&PNG_SIGNATURE);
    signed_png_bytes.extend_from_slice(&ihdr_bytes);
    signed_png_bytes.extend_from_slice(&cabx_chunk_bytes);
    signed_png_bytes.extend_from_slice(&idat_bytes);
    signed_png_bytes.extend_from_slice(&iend_bytes);

    let signed_doc = PngDocument::from_bytes(&signed_png_bytes).expect("parse signed PNG");
    let verified_report = analyze_authenticity_png(
        &signed_doc,
        &signed_png_bytes,
        Some(&rgba),
        FileContextHint {
            file_name: Some("signed_capture.png".to_owned()),
            ..Default::default()
        },
        DEFAULT_ELA_QUALITY,
        DEFAULT_ELA_SCALE,
    );

    assert_eq!(verified_report.c2pa_full.hash_status, C2paHashStatus::Verified);
    assert!(verified_report.c2pa_full.active_manifest.is_some());
    let manifest = verified_report.c2pa_full.active_manifest.as_ref().unwrap();
    assert_eq!(manifest.ingredients.len(), 1);
    assert_eq!(manifest.actions.len(), 2);
    assert!(manifest.certificate.is_some());
    assert!(verified_report
        .provenance_chain
        .iter()
        .any(|n| n.kind == ProvenanceStageKind::Origin && n.verified == Some(true)));
    assert!(!verified_report
        .contradictions
        .iter()
        .any(|c| c.id == "C2PA_DATA_HASH_BROKEN"));

    // Now flip 1 byte inside IDAT payload -> C2PA hash MUST fail and trigger High Contradiction
    let mut tampered_bytes = signed_png_bytes.clone();
    let idat_payload_pos = PNG_SIGNATURE.len() + ihdr_bytes.len() + cabx_chunk_bytes.len() + 10;
    tampered_bytes[idat_payload_pos] ^= 0x01;

    let tampered_doc = PngDocument::from_bytes(&tampered_bytes).expect("parse tampered PNG");
    let tampered_report = analyze_authenticity_png(
        &tampered_doc,
        &tampered_bytes,
        Some(&rgba),
        FileContextHint {
            file_name: Some("signed_capture.png".to_owned()),
            ..Default::default()
        },
        DEFAULT_ELA_QUALITY,
        DEFAULT_ELA_SCALE,
    );

    assert!(matches!(
        tampered_report.c2pa_full.hash_status,
        C2paHashStatus::Tampered { .. }
    ));
    let broken = tampered_report
        .contradictions
        .iter()
        .find(|c| c.id == "C2PA_DATA_HASH_BROKEN")
        .expect("must emit C2PA_DATA_HASH_BROKEN");
    assert_eq!(broken.severity, ContradictionSeverity::High);
    assert_eq!(broken.tier, EvidenceTier::HardEvidence);
    assert_eq!(tampered_report.verdict, AuthenticityVerdict::TamperedOrContradictory);
    assert_eq!(tampered_report.pillars[3].status, PillarStatus::Alert);
}

// ---------------------------------------------------------------------------
// Scenario 3: Synthetic Copy-Move Cloned PNG -> Clone Coordinates + Pillar 5 Alert
// ---------------------------------------------------------------------------

#[test]
fn scenario_3_copy_move_cloned_png_triggers_pillar_5_alert_and_contradiction() {
    let mut img = make_textured_rgba(192, 192, 99);

    // Paint a distinctive textured 40x40 patch at (24, 24) and clone it verbatim to (116, 112)
    let mut prng = 0x1234_5678u32;
    for dy in 0..40u32 {
        for dx in 0..40u32 {
            prng = prng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let r = ((prng >> 16) & 0xFF) as u8;
            let g = (((dx * 17 + dy * 29) ^ (prng >> 24)) & 0xFF) as u8;
            let b = (((dx * 31).wrapping_add(dy * 13)) & 0xFF) as u8;
            let src_idx = (((24 + dy) * img.width + (24 + dx)) * 4) as usize;
            let dst_idx = (((112 + dy) * img.width + (116 + dx)) * 4) as usize;
            img.pixels[src_idx..src_idx + 4].copy_from_slice(&[r, g, b, 255]);
            img.pixels[dst_idx..dst_idx + 4].copy_from_slice(&[r, g, b, 255]);
        }
    }

    let doc = build_png_document_from_rgba(img.width, img.height, &img.pixels, 6, None)
        .expect("build cloned PNG");
    let raw_bytes = doc.to_bytes();

    let report = analyze_authenticity_png(
        &doc,
        &raw_bytes,
        Some(&img),
        FileContextHint {
            file_name: Some("cloned_evidence.png".to_owned()),
            ..Default::default()
        },
        DEFAULT_ELA_QUALITY,
        DEFAULT_ELA_SCALE,
    );

    assert!(
        !report.copy_move.matches.is_empty(),
        "copy-move detector should locate cloned region"
    );
    assert!(report.copy_move.anomaly_score >= 30.0);
    assert_eq!(report.pillars[4].id, "local_tamper");
    assert_eq!(report.pillars[4].status, PillarStatus::Alert);
    assert!(report
        .contradictions
        .iter()
        .any(|c| c.id == "LOCAL_TAMPER_COPY_MOVE"));
    assert_eq!(report.verdict, AuthenticityVerdict::TamperedOrContradictory);
}

// ---------------------------------------------------------------------------
// Scenario 4: Timeline Paradox + XMP xmpMM:History + IPTC Record 2 + WeChat mmexport
// ---------------------------------------------------------------------------

#[test]
fn scenario_4_timeline_paradox_xmp_history_iptc_and_wechat_transmission() {
    let img = make_textured_rgba(128, 128, 303);
    let mut doc = build_png_document_from_rgba(img.width, img.height, &img.pixels, 6, None)
        .expect("build PNG");

    // 1. EXIF with ModifyDate (2024-01-10) EARLIER than DateTimeOriginal (2025-05-20) -> paradox!
    let exif_tiff = build_exif_tiff_le(
        Some("Sony"),
        Some("ILCE-7M4"),
        Some("Adobe Lightroom Classic"),
        Some("2024:01:10 08:00:00"),
        Some("2025:05:20 12:00:00"),
        Some((128, 128)),
        None,
    );
    doc.insert_chunk(1, ChunkType::EXIF, exif_tiff).unwrap();

    // 2. PNG tIME chunk
    let time_chunk = make_time_chunk(&mut doc, 2025, 5, 22, 9, 15, 0);
    doc.insert_chunk(2, time_chunk.chunk_type, time_chunk.data)
        .unwrap();

    // 3. Structured XMP with xmpMM:History + CreateDate earlier than EXIF Original
    let xmp_xml = r#"<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/"
                   xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/"
                   xmlns:stEvt="http://ns.adobe.com/xap/1.0/sType/ResourceEvent#"
                   xmp:CreatorTool="Adobe Photoshop 25.4"
                   xmp:CreateDate="2025-05-18T08:00:00Z"
                   xmp:ModifyDate="2025-05-21T10:30:00Z">
   <xmpMM:History>
    <rdf:Seq>
     <rdf:li stEvt:action="created" stEvt:when="2025-05-18T08:00:00Z" stEvt:softwareAgent="Adobe Lightroom"/>
     <rdf:li stEvt:action="saved" stEvt:when="2025-05-21T10:30:00Z" stEvt:softwareAgent="Adobe Photoshop 25.4" stEvt:changed="/"/>
    </rdf:Seq>
   </xmpMM:History>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>"#;
    let xmp_chunk = make_itxt_chunk(&mut doc, "XML:com.adobe.xmp", xmp_xml, false, None, None)
        .expect("build XMP iTXt");
    doc.insert_chunk(3, xmp_chunk.chunk_type, xmp_chunk.data)
        .unwrap();

    // 4. ImageMagick-style IPTC Record 2 hex profile chunk in PNG tEXt
    // Dataset 2:55 DateCreated = "20250520", Dataset 2:80 Byline = "Alice Reporter", Dataset 2:105 Headline = "Field Test"
    let mut iptc_raw = Vec::new();
    let push_iptc = |buf: &mut Vec<u8>, dataset: u8, val: &str| {
        buf.push(0x1C);
        buf.push(0x02);
        buf.push(dataset);
        buf.extend_from_slice(&(val.len() as u16).to_be_bytes());
        buf.extend_from_slice(val.as_bytes());
    };
    push_iptc(&mut iptc_raw, 55, "20250520");
    push_iptc(&mut iptc_raw, 80, "Alice Reporter");
    push_iptc(&mut iptc_raw, 105, "Field Test");
    let hex_body: String = iptc_raw.iter().map(|b| format!("{b:02x}")).collect();
    let raw_profile_text = format!("\niptc\n{:8}\n{hex_body}\n", iptc_raw.len());
    let iptc_chunk = make_text_chunk(&mut doc, "Raw profile type iptc", &raw_profile_text);
    doc.insert_chunk(4, iptc_chunk.chunk_type, iptc_chunk.data)
        .unwrap();

    let raw_bytes = doc.to_bytes();
    let report = analyze_authenticity_png(
        &doc,
        &raw_bytes,
        Some(&img),
        FileContextHint {
            file_name: Some("mmexport1747891200000.png".to_owned()),
            os_created_utc: Some("2025-05-23T12:00:00Z".to_owned()),
            os_modified_utc: Some("2025-05-22T09:15:00Z".to_owned()),
            ..Default::default()
        },
        DEFAULT_ELA_QUALITY,
        DEFAULT_ELA_SCALE,
    );

    // Timeline sorted chronologically and paradoxes detected
    assert!(report.timeline.len() >= 6);
    let epochs: Vec<i64> = report
        .timeline
        .iter()
        .filter_map(|e| e.timestamp_epoch_secs)
        .collect();
    assert!(epochs.windows(2).all(|w| w[0] <= w[1]), "timeline must be sorted: {epochs:?}");

    let anom_codes: Vec<&str> = report
        .timeline_anomalies
        .iter()
        .map(|a| a.code.as_str())
        .collect();
    assert!(anom_codes.contains(&"EXIF_MODIFY_BEFORE_ORIGINAL"), "codes={anom_codes:?}");
    assert!(anom_codes.contains(&"XMP_CREATE_BEFORE_EXIF_ORIGINAL"), "codes={anom_codes:?}");
    assert!(anom_codes.contains(&"OS_CREATED_AFTER_MODIFIED"), "codes={anom_codes:?}");
    assert!(report.contradictions.iter().any(|c| c.id == "TIMELINE_PARADOX"));

    // IPTC Record 2 extracted
    let iptc = report
        .container
        .iptc_8bim
        .as_ref()
        .expect("IPTC Record 2 should be parsed from PNG Raw profile");
    assert_eq!(iptc.byline.as_deref(), Some("Alice Reporter"));
    assert_eq!(iptc.headline.as_deref(), Some("Field Test"));
    assert_eq!(iptc.date_created.as_deref(), Some("20250520"));

    // WeChat mmexport transmission inference
    assert!(report
        .transmission
        .suspected_platforms
        .iter()
        .any(|p| p.name.contains("WeChat")));
    assert_eq!(report.pillars[5].id, "timeline_path");
    assert_eq!(report.pillars[5].status, PillarStatus::Alert);

    // Timestamp parser unit checks
    assert!(parse_timestamp_to_epoch_secs("2025:05:20 12:00:00").is_some());
    assert!(parse_timestamp_to_epoch_secs("2025-05-20T12:00:00Z").is_some());
    assert_eq!(
        parse_timestamp_to_epoch_secs("2025:05:20 12:00:00"),
        parse_timestamp_to_epoch_secs("2025-05-20T12:00:00Z")
    );
    assert!(parse_timestamp_to_epoch_secs("20250520").is_some());
}

// ---------------------------------------------------------------------------
// Scenario 5: AI Image (ComfyUI + National AIGC) + Neural Fusion + Fake Camera EXIF
// ---------------------------------------------------------------------------

#[test]
fn scenario_5_ai_comfyui_national_aigc_and_neural_fusion_vs_fake_camera_exif() {
    let img = make_textured_rgba(128, 128, 777);
    let mut doc = build_png_document_from_rgba(img.width, img.height, &img.pixels, 6, None)
        .expect("build AI PNG");

    // 1. ComfyUI prompt graph
    let comfy_prompt = r#"{"1":{"class_type":"CheckpointLoaderSimple","inputs":{"ckpt_name":"flux1-dev.safetensors"}},"2":{"class_type":"LoraLoader","inputs":{"lora_name":"film_grain_v2.safetensors"}},"3":{"class_type":"KSampler","inputs":{"sampler_name":"euler","seed":987654321,"steps":28}}}"#;
    let prompt_chunk = make_text_chunk(&mut doc, "prompt", comfy_prompt);
    doc.insert_chunk(1, prompt_chunk.chunk_type, prompt_chunk.data)
        .unwrap();

    // 2. Chinese National Standard AIGC metadata
    let aigc_json = r#"{"Label":"1","ContentProducer":"JimengAI","ProduceID":"JM-2026-0001","ReservedCode1":"ok"}"#;
    let aigc_chunk = make_text_chunk(&mut doc, "AIGC", aigc_json);
    doc.insert_chunk(2, aigc_chunk.chunk_type, aigc_chunk.data)
        .unwrap();

    // 3. Fake Camera EXIF grafted onto the AI image
    let fake_exif = build_exif_tiff_le(
        Some("Apple"),
        Some("iPhone 16 Pro"),
        None,
        Some("2026:03:01 18:20:00"),
        Some("2026:03:01 18:20:00"),
        Some((128, 128)),
        None,
    );
    doc.insert_chunk(3, ChunkType::EXIF, fake_exif).unwrap();

    let raw_bytes = doc.to_bytes();
    let decoded = decode_document(&doc, &PreviewOptions::default())
        .expect("decode AI PNG")
        .image;

    let mut report = analyze_authenticity_png(
        &doc,
        &raw_bytes,
        Some(&decoded),
        FileContextHint {
            file_name: Some("ComfyUI_00042_.png".to_owned()),
            ..Default::default()
        },
        DEFAULT_ELA_QUALITY,
        DEFAULT_ELA_SCALE,
    );

    assert_eq!(report.ai_report.verdict, AiVerdict::ConfirmedAi);
    assert!(report.ai_report.national_aigc.is_some());
    assert!(report
        .provenance_chain
        .iter()
        .any(|n| n.kind == ProvenanceStageKind::AiWorkflow));
    assert!(report
        .contradictions
        .iter()
        .any(|c| c.id == "CAMERA_EXIF_VS_AI_EVIDENCE"));
    assert_eq!(report.verdict, AuthenticityVerdict::TamperedOrContradictory);

    // Fuse offline neural detector prediction (must stay idempotent & enrich evidence)
    fuse_authenticity_neural(
        &mut report,
        NeuralModelResult {
            model_id: "sdxl-detector-v1".to_owned(),
            model_name: "SDXL-Forensics-ONNX".to_owned(),
            ai_probability: 0.96,
            real_probability: 0.04,
            tta_crops: 5,
            inference_ms: 82,
        },
    );
    assert_eq!(report.ai_report.verdict, AiVerdict::ConfirmedAi);
    assert!(report.ai_report.neural_result.is_some());
    let cam_ai = report
        .contradictions
        .iter()
        .find(|c| c.id == "CAMERA_EXIF_VS_AI_EVIDENCE")
        .expect("Camera vs AI contradiction must remain present");
    assert!(cam_ai.detail_zh.contains("SDXL-Forensics-ONNX"));
}

// ---------------------------------------------------------------------------
// Scenario 6: Zero Copy-Move False Positives Across All 6 Built-In Presets
// ---------------------------------------------------------------------------

#[test]
fn scenario_6_all_builtin_sample_presets_have_zero_copy_move_false_positives() {
    use lovely_png_core::{generate_sample_png, list_sample_presets};

    let presets = list_sample_presets();
    assert_eq!(presets.len(), 6, "expected 6 built-in presets");

    for preset in presets {
        let doc = generate_sample_png(preset.id)
            .unwrap_or_else(|e| panic!("failed to generate preset {}: {e}", preset.id));
        let raw = doc.to_bytes();
        let decoded = decode_document(&doc, &PreviewOptions::default())
            .ok()
            .map(|d| d.image);

        let report = analyze_authenticity_png(
            &doc,
            &raw,
            decoded.as_ref(),
            FileContextHint {
                file_name: Some(format!("{}.png", preset.id)),
                ..Default::default()
            },
            DEFAULT_ELA_QUALITY,
            DEFAULT_ELA_SCALE,
        );

        assert!(
            report.copy_move.matches.is_empty(),
            "preset {} produced copy-move false positive: {:?}",
            preset.id,
            report.copy_move
        );
        assert_eq!(
            report.copy_move.anomaly_score, 0.0,
            "preset {} should have 0 copy-move score",
            preset.id
        );
        assert!(
            !report
                .contradictions
                .iter()
                .any(|c| c.id == "LOCAL_TAMPER_COPY_MOVE"),
            "preset {} unexpectedly triggered LOCAL_TAMPER_COPY_MOVE",
            preset.id
        );

        if preset.id == "ai_artwork" {
            assert_eq!(
                report.verdict,
                AuthenticityVerdict::AiGeneratedConfirmed,
                "ai_artwork should be AiGeneratedConfirmed, got {:?} with {:?}",
                report.verdict,
                report.contradictions
            );
        } else if preset.id != "forensics_lab" {
            // forensics_lab intentionally embeds a polyglot trailing ZIP; all other presets must not be TamperedOrContradictory
            assert_ne!(
                report.verdict,
                AuthenticityVerdict::TamperedOrContradictory,
                "clean preset {} was falsely flagged TamperedOrContradictory: {:?}",
                preset.id,
                report.contradictions
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Scenario 7: Copy-Move Tiering (JPEG Q90 Clone -> Medium/ProbabilityInference)
//             & Repeated-Card UI Screenshot -> Zero False Positives
// ---------------------------------------------------------------------------

#[test]
fn scenario_7_copy_move_tiering_and_ui_screenshot_zero_false_positives() {
    // Part A: Rich 2D textured photo with a 52x52 clone re-compressed at JPEG Q=90
    // (non-exact similarity < 98.5%, no EXIF/C2PA/ELA tampering -> Medium / ProbabilityInference)
    let mut img = make_textured_rgba(256, 256, 2026);
    // Paint realistic multi-scale 2D photographic texture (3px + 7px organic detail + subtle grain)
    // inside the 52x52 source patch and clone it to non-8x8-aligned destination (163, 155).
    let mut prng = 0x9E37_79B9u32;
    let mut next_f = || -> f32 {
        prng = prng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((prng >> 8) as f32) / 16_777_216.0 - 0.5
    };
    let gw = 20usize;
    let mut fine_grid = vec![0.0_f32; gw * gw];
    let mut mid_r = vec![0.0_f32; gw * gw];
    let mut mid_g = vec![0.0_f32; gw * gw];
    let mut mid_b = vec![0.0_f32; gw * gw];
    for i in 0..(gw * gw) {
        fine_grid[i] = next_f() * 72.0;
        mid_r[i] = next_f() * 90.0;
        mid_g[i] = next_f() * 84.0;
        mid_b[i] = next_f() * 80.0;
    }
    let sample_patch = |grid: &[f32], x: u32, y: u32, cell: f32| -> f32 {
        let fx = x as f32 / cell;
        let fy = y as f32 / cell;
        let x0 = (fx.floor() as usize).min(gw - 2);
        let y0 = (fy.floor() as usize).min(gw - 2);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let top = grid[y0 * gw + x0] * (1.0 - tx) + grid[y0 * gw + x0 + 1] * tx;
        let bot = grid[(y0 + 1) * gw + x0] * (1.0 - tx) + grid[(y0 + 1) * gw + x0 + 1] * tx;
        top * (1.0 - ty) + bot * ty
    };
    for dy in 0..52u32 {
        for dx in 0..52u32 {
            let fy = sample_patch(&fine_grid, dx, dy, 3.0);
            let mr = sample_patch(&mid_r, dx, dy, 7.0);
            let mg = sample_patch(&mid_g, dx, dy, 7.0);
            let mb = sample_patch(&mid_b, dx, dy, 7.0);
            let grain = next_f() * 10.0;
            let r = (128.0 + mr + fy + grain).clamp(0.0, 255.0) as u8;
            let g = (122.0 + mg + fy + grain).clamp(0.0, 255.0) as u8;
            let b = (130.0 + mb + fy + grain).clamp(0.0, 255.0) as u8;
            let sidx = (((28 + dy) * img.width + (24 + dx)) * 4) as usize;
            let didx = (((155 + dy) * img.width + (163 + dx)) * 4) as usize;
            img.pixels[sidx..sidx + 4].copy_from_slice(&[r, g, b, 255]);
            img.pixels[didx..didx + 4].copy_from_slice(&[r, g, b, 255]);
        }
    }

    let jpeg_bytes = encode_rgba_as_jpeg(&img, 90);
    let decoded_jpg = image::load_from_memory(&jpeg_bytes)
        .expect("decode JPEG Q90")
        .to_rgba8();
    let jpg_rgba = RgbaImageBuffer {
        width: decoded_jpg.width(),
        height: decoded_jpg.height(),
        pixels: decoded_jpg.into_raw(),
    };

    let jpg_report = analyze_authenticity_generic(
        &jpeg_bytes,
        &jpg_rgba,
        ImageSourceFormat::Jpeg,
        FileContextHint {
            file_name: Some("photo_cloned_q90.jpg".to_owned()),
            ..Default::default()
        },
        DEFAULT_ELA_QUALITY,
        DEFAULT_ELA_SCALE,
    );

    assert!(
        !jpg_report.copy_move.matches.is_empty(),
        "JPEG Q=90 copy-move clone should still be detected: {:?}",
        jpg_report.copy_move
    );
    let cm_finding = jpg_report
        .contradictions
        .iter()
        .find(|c| c.id == "LOCAL_TAMPER_COPY_MOVE")
        .expect("should emit LOCAL_TAMPER_COPY_MOVE");
    assert_eq!(
        cm_finding.severity,
        ContradictionSeverity::Medium,
        "uncorroborated JPEG Q90 clone with <98.5% similarity should be Medium: {cm_finding:?}"
    );
    assert_eq!(
        cm_finding.tier,
        EvidenceTier::ProbabilityInference,
        "uncorroborated Copy-Move should be ProbabilityInference: {cm_finding:?}"
    );
    assert_ne!(
        jpg_report.verdict,
        AuthenticityVerdict::TamperedOrContradictory,
        "single Medium ProbabilityInference copy-move should not hijack verdict into TamperedOrContradictory"
    );

    // Part B: Synthetic UI screenshot with repeated identical button cards -> zero false positives
    let mut ui = RgbaImageBuffer::new_transparent(320, 200);
    for px in ui.pixels.chunks_exact_mut(4) {
        px.copy_from_slice(&[244, 246, 250, 255]);
    }
    for idx in 0..4u32 {
        let bx = 18 + (idx % 2) * 150;
        let by = 16 + (idx / 2) * 88;
        for dy in 0..70u32 {
            for dx in 0..132u32 {
                let border = dx < 2 || dy < 2 || dx >= 130 || dy >= 68;
                let badge = (10..30).contains(&dx) && (22..42).contains(&dy);
                let line = (40..118).contains(&dx) && (26..32).contains(&dy) && (dx % 8 != 0);
                let px = if border {
                    [200, 208, 220, 255]
                } else if badge {
                    [79, 70, 229, 255]
                } else if line {
                    [30, 41, 59, 255]
                } else {
                    [255, 255, 255, 255]
                };
                ui.set_pixel(bx + dx, by + dy, px);
            }
        }
    }
    let ui_doc = build_png_document_from_rgba(ui.width, ui.height, &ui.pixels, 6, None)
        .expect("build UI PNG");
    let ui_raw = ui_doc.to_bytes();
    let ui_rep = analyze_authenticity_png(
        &ui_doc,
        &ui_raw,
        Some(&ui),
        FileContextHint {
            file_name: Some("ui_dashboard.png".to_owned()),
            ..Default::default()
        },
        DEFAULT_ELA_QUALITY,
        DEFAULT_ELA_SCALE,
    );
    assert!(
        ui_rep.copy_move.matches.is_empty(),
        "UI screenshot triggered copy-move false positive: {:?}",
        ui_rep.copy_move
    );
    assert!(
        !ui_rep
            .contradictions
            .iter()
            .any(|c| c.id.starts_with("LOCAL_TAMPER_")),
        "UI screenshot triggered local tamper false positive: {:?}",
        ui_rep.contradictions
    );
    assert_ne!(ui_rep.verdict, AuthenticityVerdict::TamperedOrContradictory);

    // The pixels alone must protect this case, even after the file is renamed.
    let mut ui_rep = ui_rep;
    assert!(ui_rep.ai_report.scores.is_graphic_or_low_color);
    fuse_authenticity_ensemble(&mut ui_rep, two_high_scores());
    assert_eq!(ui_rep.verdict, AuthenticityVerdict::Inconclusive);
    assert_eq!(
        ui_rep.neural_ensemble.unwrap().recommendation,
        EnsembleRecommendationKind::Inconclusive
    );
}

fn two_high_scores() -> lovely_png_core::NeuralEnsembleReport {
    let models = [
        ("frontier", ModelSpecialty::FrontierModernAi, 0.99),
        ("community", ModelSpecialty::CrossGeneratorForensics, 0.95),
    ]
    .into_iter()
    .map(|(id, specialty, p)| {
        build_per_model_ensemble_entry(id, id, specialty, p, None, p, p, None, None, 5, 10)
    })
    .collect();
    summarize_neural_ensemble(models, vec![], vec![], false)
}

#[test]
fn camera_exif_is_not_a_forgery_when_a_model_disagrees() {
    let pixels = make_textured_rgba(320, 240, 951);
    let mut exif = b"Exif\0\0".to_vec();
    exif.extend_from_slice(&build_exif_tiff_le(
        Some("Canon"),
        Some("Canon EOS R5"),
        None,
        None,
        Some("2026:11:10 12:30:00"),
        Some((320, 240)),
        None,
    ));
    let jpeg = inject_jpeg_app_segment(&encode_rgba_as_jpeg(&pixels, 96), 0xE1, &exif);
    let mut report = analyze_authenticity_generic(
        &jpeg,
        &pixels,
        ImageSourceFormat::Jpeg,
        FileContextHint::default(),
        DEFAULT_ELA_QUALITY,
        DEFAULT_ELA_SCALE,
    );
    assert!(!report.ai_report.scores.is_graphic_or_low_color);
    assert!(report.container.exif.is_some());
    fuse_authenticity_neural(
        &mut report,
        NeuralModelResult {
            model_id: "single".into(),
            model_name: "Single".into(),
            ai_probability: 0.99,
            real_probability: 0.01,
            tta_crops: 5,
            inference_ms: 42,
        },
    );
    for pass in 0..2 {
        if pass == 1 {
            fuse_authenticity_ensemble(&mut report, two_high_scores());
            refresh_authenticity_ela(&mut report, &pixels, 90, 10.0);
        }
        assert_eq!(report.ai_report.verdict, AiVerdict::Inconclusive);
        assert_eq!(
            report.verdict,
            AuthenticityVerdict::Inconclusive,
            "{:?}",
            report.contradictions
        );
        assert!(report.summary_zh.contains("相机"));
        assert!(!report
            .contradictions
            .iter()
            .any(|c| c.id == "CAMERA_EXIF_VS_AI_EVIDENCE"));
        assert!(report.overall_risk_score < 50.0);
        assert_eq!(report.pillars[2].tier, EvidenceTier::ProbabilityInference);
    }
}

#[test]
fn renamed_screenshot_keeps_software_hint_but_comments_do_not_count() {
    let img = make_textured_rgba(192, 160, 42);
    for (key, expected) in [("Software", true), ("Comment", false)] {
        let mut doc =
            build_png_document_from_rgba(img.width, img.height, &img.pixels, 6, None).unwrap();
        let chunk = make_text_chunk(&mut doc, key, "ShareX");
        doc.insert_chunk(1, chunk.chunk_type, chunk.data).unwrap();
        let bytes = doc.to_bytes();
        let name = "IMG_0001.png";
        let batch = lovely_png_core::inspect_container_forensics(&bytes, Some(name), None);
        assert_eq!(lovely_png_core::has_screenshot_metadata(&batch), expected);
        let report = analyze_authenticity_png(
            &doc,
            &bytes,
            Some(&img),
            FileContextHint {
                file_name: Some(name.into()),
                ..Default::default()
            },
            DEFAULT_ELA_QUALITY,
            DEFAULT_ELA_SCALE,
        );
        assert_eq!(
            report
                .ai_report
                .evidence
                .iter()
                .any(|e| e.kind == lovely_png_core::AiEvidenceKind::Screenshot),
            expected
        );
    }
}

#[test]
fn screenshot_context_limits_model_claims_but_preserves_direct_provenance() {
    let img = make_textured_rgba(320, 240, 808);
    let doc = build_png_document_from_rgba(img.width, img.height, &img.pixels, 6, None).unwrap();
    let file = |name: &str| FileContextHint {
        file_name: Some(name.into()),
        ..Default::default()
    };
    let raw = doc.to_bytes();
    let analyze = |name: &str| {
        analyze_authenticity_png(
            &doc,
            &raw,
            Some(&img),
            file(name),
            DEFAULT_ELA_QUALITY,
            DEFAULT_ELA_SCALE,
        )
    };
    let mut plain = analyze("sample.png");
    assert!(!plain.ai_report.scores.is_graphic_or_low_color);
    fuse_authenticity_ensemble(&mut plain, two_high_scores());
    assert_eq!(plain.ai_report.verdict, AiVerdict::LikelyAi);
    assert_eq!(plain.verdict, AuthenticityVerdict::AiOrSyntheticSuspected);
    assert_eq!(
        plain.neural_ensemble.unwrap().recommendation,
        EnsembleRecommendationKind::FullImageAiGenerated
    );

    for name in [
        "Screenshot_20261212.png",
        "屏幕截图 2026-12-12.png",
        "螢幕截圖.png",
        "微信截图_20261212080800.png",
        "QQ截图20261212081200.png",
    ] {
        let mut capture = analyze(name);
        fuse_authenticity_ensemble(&mut capture, two_high_scores());
        assert_eq!(capture.verdict, AuthenticityVerdict::Inconclusive);
        assert_eq!(capture.ai_report.verdict, AiVerdict::Inconclusive);
        assert!(capture.summary_zh.contains("截屏"));
        assert_eq!(capture.pillars[2].status, PillarStatus::Info);
        let json: serde_json::Value =
            serde_json::from_str(&export_authenticity_report_json(&capture).unwrap()).unwrap();
        assert_eq!(json["ai_report"]["verdict"], "Inconclusive");
        assert_eq!(json["neural_ensemble"]["recommendation"], "Inconclusive");
        assert!(
            json["neural_ensemble"]["model_entries"][0]["global_ai_prob"]
                .as_f64()
                .unwrap()
                > 0.98
        );
        let html = export_authenticity_report_html(&capture, None, None);
        assert!(html.contains("证据不足 · 无法判断"));
        assert!(!html.contains("多模型倾向全图 AI 生成"));
    }

    let generated = lovely_png_core::generate_sample_png("ai_artwork").unwrap();
    let mut direct = analyze_authenticity_png(
        &generated,
        &generated.to_bytes(),
        None,
        file("Screenshot.png"),
        DEFAULT_ELA_QUALITY,
        DEFAULT_ELA_SCALE,
    );
    let mut models = two_high_scores().model_entries;
    models[1].global_ai_prob = 0.01;
    let split = summarize_neural_ensemble(models, vec![], vec![], false);
    assert_eq!(
        split.recommendation,
        EnsembleRecommendationKind::ModelDisagreementReview
    );
    fuse_authenticity_ensemble(&mut direct, split);
    assert_eq!(direct.ai_report.verdict, AiVerdict::ConfirmedAi);
    assert_eq!(direct.verdict, AuthenticityVerdict::AiGeneratedConfirmed);
    assert_eq!(direct.pillars[2].tier, EvidenceTier::HardEvidence);
}

// ---------------------------------------------------------------------------
// Scenario 8: Balanced Face-Aware + Local-Patch + Multi-Model Ensemble Engine
//             & Neural Local/Face Heatmap Overlay + Report Fusion + Exports
// ---------------------------------------------------------------------------

#[test]
fn scenario_8_neural_ensemble_fusion_and_local_overlay() {
    let img = make_textured_rgba(256, 256, 808);
    let doc = build_png_document_from_rgba(img.width, img.height, &img.pixels, 6, None)
        .expect("build PNG");
    let raw_bytes = doc.to_bytes();

    // A second model must corroborate the face contrast. The legacy
    // detector still disagrees on the whole-image score.
    let smogy_entry = build_per_model_ensemble_entry(
        "smogy_int8",
        "SMOGY Swin AI Detector",
        ModelSpecialty::LegacyDiffusion,
        0.00,
        Some(0.01),
        0.02,
        0.00,
        None,
        None,
        5,
        98,
    );
    let deepfake_entry = build_per_model_ensemble_entry(
        "deepfake_v2_int8",
        "Deepfake v2 Face Specialist",
        ModelSpecialty::FaceDeepfake,
        0.73,
        Some(0.91),
        0.91,
        0.04,
        None,
        None,
        5,
        142,
    );
    let face_box = DetectedFaceRegion {
        x: 84,
        y: 44,
        width: 88,
        height: 88,
        detect_score: 0.98,
        best_fake_prob: 0.91,
        mean_fake_prob: 0.46,
        top_model_name: "Deepfake v2 Face Specialist".to_owned(),
    };
    let tiles = vec![
        NeuralTileScore {
            x: 0,
            y: 0,
            width: 128,
            height: 128,
            is_face_region: false,
            fake_prob: 0.04,
            top_model_name: "Deepfake v2 Face Specialist".to_owned(),
        },
        NeuralTileScore {
            x: 64,
            y: 32,
            width: 128,
            height: 128,
            is_face_region: true,
            fake_prob: 0.91,
            top_model_name: "Deepfake v2 Face Specialist".to_owned(),
        },
    ];
    let face_corroboration = build_per_model_ensemble_entry(
        "three_class",
        "Three Class",
        ModelSpecialty::ThreeClassSynthetic,
        0.30,
        Some(0.89),
        0.89,
        0.08,
        None,
        None,
        5,
        100,
    );
    let fs_ensemble = summarize_neural_ensemble(
        vec![smogy_entry, deepfake_entry, face_corroboration],
        vec![face_box],
        tiles,
        true,
    );
    assert_eq!(
        fs_ensemble.recommendation,
        EnsembleRecommendationKind::LocalFaceSwapOrInpaint
    );
    assert!(fs_ensemble.effective_ai_probability >= 0.82);
    assert!(fs_ensemble.reason_zh.contains("同一人脸"));
    assert!(!fs_ensemble.reason_zh.contains('!') && !fs_ensemble.reason_zh.contains('！'));

    // Fuse into AuthenticityReport and check Pillar 3, Pillar 5, cross-check, JSON & HTML export
    let mut report = analyze_authenticity_png(
        &doc,
        &raw_bytes,
        Some(&img),
        FileContextHint {
            file_name: Some("flux2_faceswap_<script>x</script>.png".to_owned()),
            ..Default::default()
        },
        DEFAULT_ELA_QUALITY,
        DEFAULT_ELA_SCALE,
    );
    fuse_authenticity_ensemble(&mut report, fs_ensemble.clone());

    assert!(report.neural_ensemble.is_some());
    assert_eq!(
        report
            .ai_report
            .neural_result
            .as_ref()
            .unwrap()
            .model_name,
        "多模型联合复核 (3 模型)"
    );
    let contrast_finding = report
        .contradictions
        .iter()
        .find(|c| c.id == "LOCAL_NEURAL_FACESWAP_CONTRAST")
        .expect("must emit LOCAL_NEURAL_FACESWAP_CONTRAST");
    assert_eq!(contrast_finding.tier, EvidenceTier::ProbabilityInference);
    assert_eq!(contrast_finding.severity, ContradictionSeverity::Low);
    assert_eq!(report.pillars[2].id, "ai_watermark");
    assert_eq!(report.pillars[2].status, PillarStatus::Warning);
    assert_eq!(report.pillars[4].id, "local_tamper");
    assert_eq!(report.pillars[4].status, PillarStatus::Warning);
    assert!(
        report.summary_zh.contains("局部换脸") || report.summary_zh.contains("局部 AI 重绘"),
        "summary_zh should highlight local face-swap: {}",
        report.summary_zh
    );
    assert_eq!(report.verdict, AuthenticityVerdict::AiOrSyntheticSuspected);
    assert_eq!(report.ai_report.verdict, AiVerdict::Suspicious);

    // JSON export includes neural_ensemble
    let json_str = export_authenticity_report_json(&report).expect("JSON export");
    let json_val: serde_json::Value = serde_json::from_str(&json_str).expect("parse JSON");
    assert_eq!(
        json_val["neural_ensemble"]["recommendation"],
        "LocalFaceSwapOrInpaint"
    );
    assert_eq!(
        json_val["neural_ensemble"]["model_entries"]
            .as_array()
            .unwrap()
            .len(),
        3
    );

    // HTML export includes ensemble section, per-model table, and escapes XSS cleanly
    let overlay = render_neural_local_overlay(&img, &fs_ensemble);
    assert_eq!((overlay.width, overlay.height), (img.width, img.height));
    assert_eq!(overlay.pixels.len(), (img.width * img.height * 4) as usize);
    // Verify high-risk coral-red face border pixel was rendered at top edge of face box (84..172, y=44)
    let border_px = overlay.get_pixel(120, 44).expect("face border pixel");
    assert!(
        border_px[0] > 200 && border_px[1] < 110 && border_px[2] < 130 && border_px[3] == 255,
        "expected bright coral-red border on high-risk face box, got {border_px:?}"
    );
    // Verify authentic background corner (4, 4) remained dimmed neutral (no coral tint!)
    let bg_px = overlay.get_pixel(4, 4).expect("bg pixel");
    assert_eq!(bg_px[3], 255);
    assert!(
        bg_px[0] < 190,
        "background pixel should stay calm/dimmed without fake heatmap tint, got {bg_px:?}"
    );

    let html = export_authenticity_report_html(&report, Some(&img), Some(&overlay));
    assert!(html.contains("多模型神经联合复核与局部/人脸对比"));
    assert!(html.contains("Deepfake v2 Face Specialist"));
    assert!(html.contains("SMOGY Swin AI Detector"));
    assert!(!html.contains("<script>x</script>"));

    // 2. SMOGY = 0% + Deepfake v2 = 73% with NO face detected -> ModelDisagreementReview
    let dis_ensemble = summarize_neural_ensemble(
        vec![
            build_per_model_ensemble_entry(
                "smogy_int8",
                "SMOGY",
                ModelSpecialty::LegacyDiffusion,
                0.0,
                None,
                0.02,
                0.0,
                None,
                None,
                4,
                90,
            ),
            build_per_model_ensemble_entry(
                "deepfake_v2_int8",
                "Deepfake v2",
                ModelSpecialty::FaceDeepfake,
                0.73,
                None,
                0.73,
                0.52,
                None,
                None,
                4,
                125,
            ),
        ],
        vec![],
        vec![],
        false,
    );
    assert_eq!(
        dis_ensemble.recommendation,
        EnsembleRecommendationKind::ModelDisagreementReview
    );
    assert_eq!(dis_ensemble.recommended_confidence, 0.0);
    fuse_authenticity_ensemble(&mut report, dis_ensemble);
    assert_eq!(report.verdict, AuthenticityVerdict::Inconclusive);
    assert_eq!(report.ai_report.verdict, AiVerdict::Inconclusive);
    assert!(report
        .contradictions
        .iter()
        .all(|c| c.id != "LOCAL_NEURAL_FACESWAP_CONTRAST"));

    // 3. One confident detector and one strong negative require review.
    let full_ai_ensemble = summarize_neural_ensemble(
        vec![
            build_per_model_ensemble_entry(
                "frontier_2026_fp16",
                "Frontier 2026 FLUX.2",
                ModelSpecialty::FrontierModernAi,
                0.99,
                None,
                0.98,
                0.94,
                None,
                None,
                5,
                240,
            ),
            build_per_model_ensemble_entry(
                "smogy_int8",
                "SMOGY",
                ModelSpecialty::LegacyDiffusion,
                0.01,
                None,
                0.02,
                0.01,
                None,
                None,
                5,
                95,
            ),
        ],
        vec![],
        vec![],
        true,
    );
    assert_eq!(
        full_ai_ensemble.recommendation,
        EnsembleRecommendationKind::ModelDisagreementReview
    );
    assert!(full_ai_ensemble.max_model_spread > 0.95);
    fuse_authenticity_ensemble(&mut report, full_ai_ensemble);
    assert_eq!(report.verdict, AuthenticityVerdict::Inconclusive);
    assert_eq!(report.ai_report.verdict, AiVerdict::Inconclusive);
    assert_eq!(report.pillars[2].tier, EvidenceTier::ProbabilityInference);
    assert_eq!(report.pillars[2].status, PillarStatus::Info);

    // 4. All models < 10% -> ConsistentAuthentic (plus teal face border check in overlay)
    let auth_ensemble = summarize_neural_ensemble(
        vec![
            build_per_model_ensemble_entry(
                "frontier_2026_fp16",
                "Frontier 2026 FLUX.2",
                ModelSpecialty::FrontierModernAi,
                0.04,
                Some(0.05),
                0.06,
                0.03,
                None,
                None,
                5,
                210,
            ),
            build_per_model_ensemble_entry(
                "ai_deepfake_real_3class",
                "3-Class Model",
                ModelSpecialty::ThreeClassSynthetic,
                0.07,
                Some(0.08),
                0.08,
                0.05,
                Some(ThreeClassProbs {
                    artificial: 0.04,
                    deepfake: 0.03,
                    real: 0.93,
                }),
                Some(ThreeClassProbs {
                    artificial: 0.03,
                    deepfake: 0.05,
                    real: 0.92,
                }),
                5,
                160,
            ),
        ],
        vec![DetectedFaceRegion {
            x: 84,
            y: 44,
            width: 88,
            height: 88,
            detect_score: 0.96,
            best_fake_prob: 0.08,
            mean_fake_prob: 0.065,
            top_model_name: "3-Class Model".to_owned(),
        }],
        vec![],
        true,
    );
    assert_eq!(
        auth_ensemble.recommendation,
        EnsembleRecommendationKind::ConsistentAuthentic
    );
    assert!(auth_ensemble.effective_ai_probability < 0.10);

    let auth_overlay = render_neural_local_overlay(&img, &auth_ensemble);
    let safe_border = auth_overlay.get_pixel(120, 44).expect("safe face border");
    assert!(
        safe_border[1] > 150 && safe_border[0] < 90,
        "expected teal/green border for authentic face (< 0.40), got {safe_border:?}"
    );
}
