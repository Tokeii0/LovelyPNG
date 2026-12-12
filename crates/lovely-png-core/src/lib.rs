pub mod ai_detect;
pub mod apng;
pub mod authenticity;
pub mod authenticity_c2pa;
pub mod authenticity_container;
pub mod authenticity_tamper;
pub mod answer_report;
pub mod carving;
pub mod color_lab;
pub mod decoder;
pub mod forensics;
pub mod metadata;
pub mod optimize;
pub mod parser;
pub mod preset_blocks;
pub mod repair;
pub mod samples;
pub mod scanline;
pub mod similarity;
pub mod types;
pub mod validator;

pub use ai_detect::{
    build_per_model_ensemble_entry, compute_model_effective_prob, detect_ai_generic_image,
    detect_ai_image, format_ai_report_summary, fuse_neural_result, render_ai_visual_overlay,
    strip_all_ai_traces, summarize_neural_ensemble, AiCanvasVisualMode, AiDetectionReport,
    AiEvidenceItem, AiEvidenceKind, AiEvidenceStrength, AiSignalScores, AiStripSummary, AiVerdict,
    C2paInfo, DetectedFaceRegion, EnsembleRecommendationKind, ImageSourceFormat, ModelSpecialty,
    NationalAigcInfo, NeuralEnsembleReport, NeuralModelResult, NeuralTileScore,
    PerModelEnsembleEntry, StealthWatermarkInfo, ThreeClassProbs,
};
pub use authenticity::{
    analyze_authenticity_generic, analyze_authenticity_png, export_authenticity_report_html,
    export_authenticity_report_json, fuse_authenticity_ensemble, fuse_authenticity_neural,
    has_screenshot_metadata, is_screenshot_filename, parse_timestamp_to_epoch_secs,
    refresh_authenticity_ela, AuthenticityReport, AuthenticityVerdict, ContradictionFinding,
    ContradictionSeverity, EvidenceTier, FileContextHint, PillarStatus, PillarSummary,
    ProvenanceNode, ProvenanceStageKind, TimelineAnomaly, TimelineEvent, ToolCategory,
    ToolFingerprint, TransmissionPathReport, TransmissionPlatformHint,
};
pub use authenticity_c2pa::{
    analyze_c2pa_bytes, analyze_c2pa_full, decode_cbor, decode_cbor_prefix,
    detect_extended_platform_signatures, extract_jumbf_from_container, hex_encode,
    parse_cose_sign1_certificate, parse_jumbf_boxes, probe_invisible_watermark_dwtdct, sha256,
    sha384, sha512, ByteRange, C2paActionItem, C2paCertificateInfo, C2paFullReport,
    C2paGeneratorInfo, C2paHashStatus, C2paIngredientItem, C2paManifestDetail, CborError,
    CborValue, ExtractedJumbfContainer, InvisibleWatermarkFinding, JumbfBox, JumbfDesc,
    PlatformRegion, PlatformSignatureHit, Sha256Hasher, Sha384Hasher, Sha512Hasher,
    SignatureStrength, WatermarkConfidenceTier,
};
pub use authenticity_container::{
    analyze_codec_fingerprint, detect_format_magic, inspect_container_forensics,
    inspect_file_magic, parse_deep_exif, parse_iptc_and_8bim, parse_structured_xmp,
    CodecFingerprintReport, ContainerForensicsReport, DeepExifInfo, DetectedFileFormat,
    GpsCoordinates, Iptc8bimInfo, JpegCodecFingerprint, JpegQuantTable, MagicInspectionReport,
    PhotoshopResourceEntry, PngCodecFingerprint, PolyglotTrailingInfo, StructuredXmpInfo,
    XmpHistoryEntry,
};
pub use authenticity_tamper::{
    analyze_ela, analyze_jpeg_block_grid, compare_exif_thumbnail, detect_copy_move,
    render_block_grid_overlay, render_copy_move_overlay, render_ela_overlay,
    render_neural_local_overlay, BlockGridReport, CopyMoveMatch, CopyMoveReport, ElaReport,
    ExifThumbnailReport, TamperRegion, DEFAULT_ELA_QUALITY, DEFAULT_ELA_SCALE,
};
pub use carving::*;
pub use decoder::{
    build_png_document_from_rgba, decode_document, decode_document_fast_preview,
    decode_idat_stream, downscale_rgba_fast, encode_rgba_to_png_chunks, encode_scanlines_to_idat,
    inspect_pixel, render_diff_heatmap, render_side_by_side_preview, FilterStrategy,
    RawDecodedImage,
};
pub use forensics::{
    render_stego_spotlight_overlay, run_deep_search, DeepSearchCategory, DeepSearchFinding,
    DeepSearchReport, DeepSearchTarget, PixelStegoLocation, StegoBitSample,
    StegoOverlayVisualMode, StegoProofStep,
};
pub use parser::compute_crc;
pub use preset_blocks::*;
pub use repair::*;
pub use samples::{generate_sample_png, list_sample_presets};
pub use scanline::{
    export_raw_unfiltered_scanlines, format_scanline_hex_lines, inspect_scanlines,
    patch_scanline_filter_bytes, reencode_idat_with_filter, zero_scanline_padding_bits,
    FilterReencodeResult, ScanlineReport, ScanlineRowInfo,
};
pub use similarity::{
    align_image_pair, center_crop_rgba, compute_dhash, compute_image_similarity, compute_phash,
    encode_rgba_to_png_bytes, format_similarity_report_text, render_similarity_diff_image,
    resize_rgba_bilinear, SimilarityAlignMode, SimilarityDiffVisualMode, SimilarityReport,
    SimilarityVerdict,
};
pub use types::*;
pub use validator::{evaluate_chunk_drop, validate_document};

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::ZlibEncoder;
    use flate2::Compression;
    use std::io::Write;

    fn make_chunk_bytes(chunk_type: [u8; 4], data: &[u8], crc_override: Option<u32>) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + data.len());
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(&chunk_type);
        out.extend_from_slice(data);
        let crc = crc_override.unwrap_or_else(|| compute_crc(&chunk_type, data));
        out.extend_from_slice(&crc.to_be_bytes());
        out
    }

    fn compress_zlib(raw: &[u8]) -> Vec<u8> {
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(raw).unwrap();
        enc.finish().unwrap()
    }

    #[test]
    fn parser_round_trip_preserves_exact_bytes_including_corrupt_and_trailing() {
        let mut raw = vec![0x00, b'B', b'A', b'D', 0x0D, 0x0A, 0x1A, 0x0A]; // invalid signature
        let ihdr = IhdrInfo {
            width: 2,
            height: 2,
            bit_depth: 8,
            color_type: ColorType::Rgba,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        raw.extend_from_slice(&make_chunk_bytes(*b"IHDR", &ihdr.to_bytes(), Some(0xDEAD_BEEF))); // bad CRC
        raw.extend_from_slice(&make_chunk_bytes(*b"tEXt", b"Key\0Val", None));
        raw.extend_from_slice(&make_chunk_bytes(*b"IEND", &[], None));
        raw.extend_from_slice(b"HIDDEN_TRAILING_PAYLOAD_12345");

        let doc = PngDocument::from_bytes(&raw).expect("fault-tolerant parser should succeed");
        assert!(!doc.signature_valid);
        assert_eq!(doc.chunks.len(), 3);
        assert!(!doc.chunks[0].crc_valid);
        assert_eq!(doc.chunks[0].crc, 0xDEAD_BEEF);
        assert!(doc.chunks[1].crc_valid);
        assert_eq!(doc.trailing_data, b"HIDDEN_TRAILING_PAYLOAD_12345");
        assert_eq!(doc.to_bytes(), raw);
        assert_eq!(doc.total_byte_size(), raw.len());

        // Truncated chunk without IEND should also round-trip byte-for-byte without panic
        let mut truncated = PNG_SIGNATURE.to_vec();
        truncated.extend_from_slice(&make_chunk_bytes(*b"IHDR", &ihdr.to_bytes(), None));
        truncated.extend_from_slice(&[0x00, 0x00, 0x00, 0x50, b'I', b'D', b'A', b'T', 0xAA, 0xBB]);
        let doc2 = PngDocument::from_bytes(&truncated).unwrap();
        assert_eq!(doc2.chunks.len(), 1);
        assert_eq!(doc2.trailing_data.len(), 10);
        assert_eq!(doc2.to_bytes(), truncated);
    }

    #[test]
    fn parser_mutations_crc_idat_merge_split_and_chunk_io() {
        let mut doc = generate_sample_png("studio_demo").unwrap();
        let orig_bytes = doc.to_bytes();
        let parsed = PngDocument::from_bytes(&orig_bytes).unwrap();
        assert_eq!(parsed.to_bytes(), orig_bytes);

        // Corrupt a byte without recalc CRC, then repair
        let text_id = doc.first_chunk(ChunkType::TEXT).unwrap().id;
        let old_byte = doc.chunk_by_id(text_id).unwrap().data[0];
        doc.patch_chunk_byte(text_id, 0, old_byte ^ 0xFF, false).unwrap();
        assert!(!doc.chunk_by_id(text_id).unwrap().crc_valid);
        let issues = validate_document(&doc);
        assert!(issues.iter().any(|i| i.code == "BAD_CRC"));
        let fixed = doc.recalc_all_crcs();
        assert_eq!(fixed, 1);
        assert!(doc.chunk_by_id(text_id).unwrap().crc_valid);

        // Duplicate, export, remove, re-import
        let dup_id = doc.duplicate_chunk(text_id).unwrap();
        let exported = doc.export_chunk_bytes(dup_id).unwrap();
        doc.remove_chunk(dup_id).unwrap();
        let imported_id = doc.import_chunk_bytes(&exported, 2).unwrap();
        assert!(doc.chunk_by_id(imported_id).unwrap().crc_valid);
        doc.remove_chunk(imported_id).unwrap();

        // Split IDAT into chunks of 512 bytes, decode must remain pixel-identical!
        let before_decode = decode_document(&doc, &PreviewOptions::default()).unwrap();
        let split_ids = doc.split_idat_chunks(512).unwrap();
        assert!(split_ids.len() > 1);
        assert!(validate_document(&doc)
            .iter()
            .all(|i| i.severity != ValidationSeverity::Error));
        let after_split = decode_document(&doc, &PreviewOptions::default()).unwrap();
        assert_eq!(before_decode.image, after_split.image);

        // Merge back to 1 IDAT
        let merged_id = doc.merge_idat_chunks().unwrap().unwrap();
        assert_eq!(doc.chunks_of_type(ChunkType::IDAT).count(), 1);
        assert_eq!(doc.first_chunk(ChunkType::IDAT).unwrap().id, merged_id);
        let after_merge = decode_document(&doc, &PreviewOptions::default()).unwrap();
        assert_eq!(before_decode.image, after_merge.image);
    }

    #[test]
    fn validator_and_smart_drop_rules_across_all_safety_modes() {
        let doc = generate_sample_png("pixel_palette").unwrap();
        // Order: 0=IHDR, 1=sRGB, 2=PLTE, 3=tRNS, 4=bKGD, 5=tEXt, 6=IDAT, 7=IEND
        let ihdr_idx = doc.chunks.iter().position(|c| c.chunk_type == ChunkType::IHDR).unwrap();
        let plte_idx = doc.chunks.iter().position(|c| c.chunk_type == ChunkType::PLTE).unwrap();
        let idat_idx = doc.chunks.iter().position(|c| c.chunk_type == ChunkType::IDAT).unwrap();
        let iend_idx = doc.chunks.iter().position(|c| c.chunk_type == ChunkType::IEND).unwrap();

        // Dragging IHDR away from 0:
        let guided_ihdr = evaluate_chunk_drop(&doc, ihdr_idx, 3, EditSafetyMode::Guided);
        assert!(guided_ihdr.allowed);
        assert!(guided_ihdr.snapped);
        assert_eq!(guided_ihdr.target_index, 0);
        assert!(guided_ihdr.violation.is_some());

        let expert_ihdr = evaluate_chunk_drop(&doc, ihdr_idx, 3, EditSafetyMode::ExpertWarn);
        assert!(!expert_ihdr.allowed);
        assert_eq!(expert_ihdr.target_index, ihdr_idx);
        assert!(expert_ihdr.violation.is_some());

        let free_ihdr = evaluate_chunk_drop(&doc, ihdr_idx, 3, EditSafetyMode::FreeExperiment);
        assert!(free_ihdr.allowed);
        assert!(!free_ihdr.snapped);
        assert_eq!(free_ihdr.target_index, 3);
        assert!(free_ihdr.violation.is_some());

        // Dragging PLTE after IDAT:
        let guided_plte = evaluate_chunk_drop(&doc, plte_idx, iend_idx, EditSafetyMode::Guided);
        assert!(guided_plte.allowed);
        assert!(guided_plte.snapped);
        assert!(guided_plte.target_index < idat_idx);

        let expert_plte = evaluate_chunk_drop(&doc, plte_idx, iend_idx, EditSafetyMode::ExpertWarn);
        assert!(!expert_plte.allowed);
        assert!(expert_plte.violation.is_some());

        // Non-contiguous IDAT drop prevention:
        let mut split_doc = doc.clone();
        split_doc.split_idat_chunks(128).unwrap();
        let first_idat = split_doc
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::IDAT)
            .unwrap();
        let text_idx = split_doc
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::TEXT)
            .unwrap();
        // Try dropping tEXt between first_idat and second_idat
        let drop_mid = evaluate_chunk_drop(
            &split_doc,
            text_idx,
            first_idat + 1,
            EditSafetyMode::ExpertWarn,
        );
        assert!(!drop_mid.allowed);
        assert!(drop_mid.violation.is_some());

        // Actually break order in FreeExperiment and verify validator catches it
        let mut broken = doc.clone();
        broken.move_chunk(plte_idx, idat_idx).unwrap();
        let issues = validate_document(&broken);
        assert!(issues.iter().any(|i| i.code == "PLTE_AFTER_IDAT"));
    }

    #[test]
    fn decoder_handles_all_color_types_bit_depths_and_trns() {
        // 1. Grayscale 1-bit with tRNS
        {
            let ihdr = IhdrInfo {
                width: 4,
                height: 1,
                bit_depth: 1,
                color_type: ColorType::Grayscale,
                compression: 0,
                filter: 0,
                interlace: 0,
            };
            // pixels: 1, 0, 1, 0 -> 0b1010_0000 = 0xA0
            let idat = compress_zlib(&[0, 0xA0]);
            let mut doc = PngDocument::new_empty();
            doc.insert_chunk(0, ChunkType::IHDR, ihdr.to_bytes().to_vec()).unwrap();
            doc.insert_chunk(1, ChunkType::TRNS, vec![0, 0]).unwrap(); // sample 0 is transparent
            doc.insert_chunk(2, ChunkType::IDAT, idat).unwrap();
            doc.insert_chunk(3, ChunkType::IEND, vec![]).unwrap();

            let out = decode_document(&doc, &PreviewOptions::default()).unwrap();
            assert_eq!(out.image.get_pixel(0, 0), Some([255, 255, 255, 255]));
            assert_eq!(out.image.get_pixel(1, 0), Some([0, 0, 0, 0]));

            // Turning apply_trns off makes sample 0 opaque!
            let no_trns = decode_document(
                &doc,
                &PreviewOptions {
                    apply_trns: false,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(no_trns.image.get_pixel(1, 0), Some([0, 0, 0, 255]));
        }

        // 2. Grayscale 2-bit and 4-bit
        {
            let ihdr = IhdrInfo {
                width: 4,
                height: 1,
                bit_depth: 2,
                color_type: ColorType::Grayscale,
                compression: 0,
                filter: 0,
                interlace: 0,
            };
            // samples: 0, 1, 2, 3 -> 0b00_01_10_11 = 0x1B
            let idat = compress_zlib(&[0, 0x1B]);
            let mut doc = PngDocument::new_empty();
            doc.insert_chunk(0, ChunkType::IHDR, ihdr.to_bytes().to_vec()).unwrap();
            doc.insert_chunk(1, ChunkType::IDAT, idat).unwrap();
            doc.insert_chunk(2, ChunkType::IEND, vec![]).unwrap();
            let out = decode_document(&doc, &PreviewOptions::default()).unwrap();
            assert_eq!(out.image.get_pixel(0, 0), Some([0, 0, 0, 255]));
            assert_eq!(out.image.get_pixel(1, 0), Some([85, 85, 85, 255]));
            assert_eq!(out.image.get_pixel(2, 0), Some([170, 170, 170, 255]));
            assert_eq!(out.image.get_pixel(3, 0), Some([255, 255, 255, 255]));
        }

        // 3. Grayscale 16-bit + GrayscaleAlpha 16-bit
        {
            let ihdr = IhdrInfo {
                width: 2,
                height: 1,
                bit_depth: 16,
                color_type: ColorType::GrayscaleAlpha,
                compression: 0,
                filter: 0,
                interlace: 0,
            };
            let idat = compress_zlib(&[0, 0x80, 0x00, 0xFF, 0x00, 0x20, 0x00, 0x40, 0x00]);
            let mut doc = PngDocument::new_empty();
            doc.insert_chunk(0, ChunkType::IHDR, ihdr.to_bytes().to_vec()).unwrap();
            doc.insert_chunk(1, ChunkType::IDAT, idat).unwrap();
            doc.insert_chunk(2, ChunkType::IEND, vec![]).unwrap();
            let out = decode_document(&doc, &PreviewOptions::default()).unwrap();
            assert_eq!(out.image.get_pixel(0, 0), Some([0x80, 0x80, 0x80, 0xFF]));
            assert_eq!(out.image.get_pixel(1, 0), Some([0x20, 0x20, 0x20, 0x40]));
        }

        // 4. RGB 16-bit with tRNS
        {
            let ihdr = IhdrInfo {
                width: 2,
                height: 1,
                bit_depth: 16,
                color_type: ColorType::Rgb,
                compression: 0,
                filter: 0,
                interlace: 0,
            };
            let idat = compress_zlib(&[
                0, // filter
                0x11, 0x22, 0x33, 0x44, 0x55, 0x66, // pixel 0 (matches tRNS)
                0xAA, 0x00, 0xBB, 0x00, 0xCC, 0x00, // pixel 1
            ]);
            let mut doc = PngDocument::new_empty();
            doc.insert_chunk(0, ChunkType::IHDR, ihdr.to_bytes().to_vec()).unwrap();
            doc.insert_chunk(1, ChunkType::TRNS, vec![0x11, 0x22, 0x33, 0x44, 0x55, 0x66])
                .unwrap();
            doc.insert_chunk(2, ChunkType::IDAT, idat).unwrap();
            doc.insert_chunk(3, ChunkType::IEND, vec![]).unwrap();
            let out = decode_document(&doc, &PreviewOptions::default()).unwrap();
            assert_eq!(out.image.get_pixel(0, 0), Some([0x11, 0x33, 0x55, 0]));
            assert_eq!(out.image.get_pixel(1, 0), Some([0xAA, 0xBB, 0xCC, 255]));
        }

        // 5. Indexed 4-bit + RGBA 16-bit
        {
            let ihdr = IhdrInfo {
                width: 2,
                height: 1,
                bit_depth: 4,
                color_type: ColorType::Indexed,
                compression: 0,
                filter: 0,
                interlace: 0,
            };
            let idat = compress_zlib(&[0, 0x12]); // indices 1 and 2
            let mut doc = PngDocument::new_empty();
            doc.insert_chunk(0, ChunkType::IHDR, ihdr.to_bytes().to_vec()).unwrap();
            doc.insert_chunk(
                1,
                ChunkType::PLTE,
                vec![0, 0, 0, 10, 20, 30, 200, 150, 100],
            )
            .unwrap();
            doc.insert_chunk(2, ChunkType::TRNS, vec![0, 128]).unwrap();
            doc.insert_chunk(3, ChunkType::IDAT, idat).unwrap();
            doc.insert_chunk(4, ChunkType::IEND, vec![]).unwrap();
            let out = decode_document(&doc, &PreviewOptions::default()).unwrap();
            assert_eq!(out.image.get_pixel(0, 0), Some([10, 20, 30, 128]));
            assert_eq!(out.image.get_pixel(1, 0), Some([200, 150, 100, 255]));
            assert_eq!(out.palette_indices, Some(vec![1, 2]));
        }

        {
            let ihdr = IhdrInfo {
                width: 1,
                height: 1,
                bit_depth: 16,
                color_type: ColorType::Rgba,
                compression: 0,
                filter: 0,
                interlace: 0,
            };
            let idat = compress_zlib(&[0, 0x10, 0x01, 0x20, 0x02, 0x30, 0x03, 0x40, 0x04]);
            let mut doc = PngDocument::new_empty();
            doc.insert_chunk(0, ChunkType::IHDR, ihdr.to_bytes().to_vec()).unwrap();
            doc.insert_chunk(1, ChunkType::IDAT, idat).unwrap();
            doc.insert_chunk(2, ChunkType::IEND, vec![]).unwrap();
            let out = decode_document(&doc, &PreviewOptions::default()).unwrap();
            assert_eq!(out.image.get_pixel(0, 0), Some([0x10, 0x20, 0x30, 0x40]));
        }
    }

    #[test]
    fn decoder_handles_adam7_interlaced_non_multiple_of_8() {
        let w = 13u32;
        let h = 11u32;
        let ihdr = IhdrInfo {
            width: w,
            height: h,
            bit_depth: 8,
            color_type: ColorType::Rgba,
            compression: 0,
            filter: 0,
            interlace: 1,
        };

        // Ground truth pixels: unique per (x, y)
        let pixel_at = |x: u32, y: u32| -> [u8; 4] {
            [(x * 19) as u8, (y * 23) as u8, ((x + y) * 11) as u8, 255]
        };

        // Encode 7 Adam7 passes manually with varying filters (0..4)
        const X_START: [u32; 7] = [0, 4, 0, 2, 0, 1, 0];
        const X_STEP: [u32; 7] = [8, 8, 4, 4, 2, 2, 1];
        const Y_START: [u32; 7] = [0, 0, 4, 0, 2, 0, 1];
        const Y_STEP: [u32; 7] = [8, 8, 8, 4, 4, 2, 2];

        let mut raw_stream = Vec::new();
        for pass in 0..7 {
            if w <= X_START[pass] || h <= Y_START[pass] {
                continue;
            }
            let pass_w = (w - X_START[pass]).div_ceil(X_STEP[pass]);
            let pass_h = (h - Y_START[pass]).div_ceil(Y_STEP[pass]);
            for py in 0..pass_h {
                raw_stream.push(0); // Filter 0 = None
                for px in 0..pass_w {
                    let x = X_START[pass] + px * X_STEP[pass];
                    let y = Y_START[pass] + py * Y_STEP[pass];
                    raw_stream.extend_from_slice(&pixel_at(x, y));
                }
            }
        }

        let mut doc = PngDocument::new_empty();
        doc.insert_chunk(0, ChunkType::IHDR, ihdr.to_bytes().to_vec()).unwrap();
        doc.insert_chunk(1, ChunkType::IDAT, compress_zlib(&raw_stream)).unwrap();
        doc.insert_chunk(2, ChunkType::IEND, vec![]).unwrap();

        let out = decode_document(&doc, &PreviewOptions::default()).unwrap();
        for y in 0..h {
            for x in 0..w {
                assert_eq!(out.image.get_pixel(x, y), Some(pixel_at(x, y)));
            }
        }
    }

    #[test]
    fn preview_options_gamma_bkgd_channel_diff_and_inspector() {
        let doc = generate_sample_png("studio_demo").unwrap();
        let normal = decode_document(&doc, &PreviewOptions::default()).unwrap();

        // Gamma shift should visibly alter midtones
        let bright = decode_document(
            &doc,
            &PreviewOptions {
                override_gamma: Some(1.0),
                ..Default::default()
            },
        )
        .unwrap();
        assert_ne!(normal.image.pixels, bright.image.pixels);

        // bKGD compositing eliminates transparency
        let with_bkgd = decode_document(
            &doc,
            &PreviewOptions {
                apply_bkgd: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(with_bkgd.image.get_pixel(0, 0), Some([250, 245, 236, 255]));

        // Channel isolation produces grayscale RGB with full alpha
        let alpha_view = decode_document(
            &doc,
            &PreviewOptions {
                channel: ChannelView::Alpha,
                ..Default::default()
            },
        )
        .unwrap();
        let corner_alpha = alpha_view.image.get_pixel(0, 0).unwrap();
        assert_eq!(corner_alpha, [0, 0, 0, 255]);

        // Diff heatmap & side-by-side preview
        let diff = render_diff_heatmap(&normal.image, &bright.image);
        assert_eq!(diff.width, normal.image.width);
        assert_eq!(diff.height, normal.image.height);
        let split = render_side_by_side_preview(&normal.image, &bright.image, 0.5);
        assert_eq!(split.width, normal.image.width);

        // Pixel inspector
        let sample = inspect_pixel(&normal, 128, 128).unwrap();
        assert_eq!(sample.x, 128);
        assert_eq!(sample.y, 128);
        assert!(sample.scanline_filter.is_some());
    }

    #[test]
    fn all_six_sample_presets_generate_validate_and_decode_cleanly() {
        let presets = list_sample_presets();
        assert_eq!(presets.len(), 6);

        for preset in &presets {
            let doc = generate_sample_png(preset.id).expect(preset.id);
            let serialized = doc.to_bytes();
            let reparsed = PngDocument::from_bytes(&serialized).unwrap();
            assert_eq!(reparsed.to_bytes(), serialized, "round-trip failed for {}", preset.id);

            let issues = validate_document(&doc);
            let errors: Vec<_> = issues
                .iter()
                .filter(|i| i.severity == ValidationSeverity::Error)
                .collect();

            if preset.id == "corrupted_demo" {
                assert!(
                    !errors.is_empty(),
                    "corrupted_demo must intentionally carry validation errors"
                );
                let repaired = auto_repair_png(None, &doc).expect("auto_repair corrupted_demo");
                assert_eq!(repaired.remaining_errors, 0);
                let decoded = decode_document(&repaired.repaired_doc, &PreviewOptions::default()).unwrap();
                assert_eq!((decoded.image.width, decoded.image.height), (256, 256));
                assert!(decoded.warnings.is_empty());
                continue;
            }

            assert!(
                errors.is_empty(),
                "sample {} had unexpected validation errors: {:?}",
                preset.id,
                errors
            );

            let decoded = decode_document(&doc, &PreviewOptions::default()).unwrap();
            assert!(decoded.image.width >= 256);
            assert!(decoded.image.height >= 240);
            assert!(decoded.warnings.is_empty(), "warnings for {}: {:?}", preset.id, decoded.warnings);
        }

        // Verify pixel_palette specifics
        let pal_doc = generate_sample_png("pixel_palette").unwrap();
        let pal_dec = decode_document(&pal_doc, &PreviewOptions::default()).unwrap();
        assert_eq!(pal_dec.ihdr.color_type, ColorType::Indexed);
        assert_eq!(pal_dec.palette_rgb.as_ref().unwrap().len(), 16);
        assert_eq!(pal_dec.trns_raw.as_deref(), Some(&[0u8, 72, 156][..]));
        // Ensure all 16 palette indices are actually present on canvas
        let indices = pal_dec.palette_indices.as_ref().unwrap();
        for idx in 0u8..16 {
            assert!(indices.contains(&idx), "palette index {idx} unused in pixel_palette");
        }

        // Verify ai_artwork specifics (tEXt, iTXt, tIME, eXIf)
        let ai_doc = generate_sample_png("ai_artwork").unwrap();
        assert!(ai_doc.first_chunk(ChunkType::EXIF).is_some());
        assert!(ai_doc.first_chunk(ChunkType::TIME).is_some());
        assert!(ai_doc.chunks_of_type(ChunkType::ITXT).count() >= 2);
        assert!(ai_doc.chunks_of_type(ChunkType::TEXT).count() >= 3);

        // Verify bouncing_apng specifics (acTL + 8 fcTL + 7 fdAT)
        let apng_doc = generate_sample_png("bouncing_apng").unwrap();
        assert!(apng_doc.first_chunk(ChunkType::ACTL).is_some());
        assert_eq!(apng_doc.chunks_of_type(ChunkType::FCTL).count(), 8);
        assert_eq!(apng_doc.chunks_of_type(ChunkType::FDAT).count(), 7);

        // Verify forensics_lab specifics:
        // 1) All 5 filter bands (0..=4) preserved accurately
        // 2) Secret ASCII message recoverable from Red LSB
        // 3) Hidden trailing payload after IEND detected by validator
        let fl_doc = generate_sample_png("forensics_lab").unwrap();
        assert!(fl_doc
            .trailing_data
            .starts_with(b"PK\x03\x04LOVELYPNG_HIDDEN_TRAILER"));
        let fl_issues = validate_document(&fl_doc);
        assert!(fl_issues
            .iter()
            .any(|i| i.code == "TRAILING_DATA_AFTER_IEND"));

        let fl_dec = decode_document(&fl_doc, &PreviewOptions::default()).unwrap();
        assert_eq!(fl_dec.raw_scanline_filters.len(), 256);
        for f in 0u8..=4 {
            assert!(
                fl_dec.raw_scanline_filters.contains(&f),
                "filter {f} missing in forensics_lab"
            );
        }
        assert_eq!(fl_dec.raw_scanline_filters[0], 0);
        assert_eq!(fl_dec.raw_scanline_filters[60], 1);
        assert_eq!(fl_dec.raw_scanline_filters[120], 2);
        assert_eq!(fl_dec.raw_scanline_filters[170], 3);
        assert_eq!(fl_dec.raw_scanline_filters[230], 4);

        // Extract Red LSB message from first 35 bytes
        let expected_msg = b"LOVELYPNG-SECRET-LSB-WATERMARK-2026";
        let mut recovered = Vec::with_capacity(expected_msg.len());
        for byte_idx in 0..expected_msg.len() {
            let mut b = 0u8;
            for bit in 0..8 {
                let px_i = byte_idx * 8 + bit;
                let r = fl_dec.image.pixels[px_i * 4];
                b = (b << 1) | (r & 1);
            }
            recovered.push(b);
        }
        assert_eq!(recovered.as_slice(), expected_msg);
    }

    #[test]
    fn all_five_png_filters_roundtrip_pixel_exact() {
        let w = 17u32;
        let h = 13u32;
        let mut pixels = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                pixels.push(((x * 17 + y * 31) & 0xFF) as u8);
                pixels.push(((x * 7 + y * 53) & 0xFF) as u8);
                pixels.push((((x * 29) ^ (y * 13)) & 0xFF) as u8);
                pixels.push(if (x + y) % 3 == 0 { 128 } else { 255 });
            }
        }
        for filter in 0u8..=4 {
            let doc = build_png_document_from_rgba(w, h, &pixels, 6, Some(filter)).unwrap();
            let decoded = decode_document(&doc, &PreviewOptions::default()).unwrap();
            assert_eq!(decoded.image.pixels, pixels, "mismatch for filter {filter}");
            assert_eq!(decoded.raw_scanline_filters, vec![filter; h as usize]);
        }
        // Also verify adaptive filter selection roundtrips pixel-exact
        let adaptive_doc = build_png_document_from_rgba(w, h, &pixels, 6, None).unwrap();
        let adaptive_dec = decode_document(&adaptive_doc, &PreviewOptions::default()).unwrap();
        assert_eq!(adaptive_dec.image.pixels, pixels);
    }

    #[test]
    fn preview_highlights_and_apng_validation_diagnostics() {
        // Highlight palette index & highlight transparent should alter pixels cleanly without panic
        let pal_doc = generate_sample_png("pixel_palette").unwrap();
        let normal = decode_document(&pal_doc, &PreviewOptions::default()).unwrap();
        let highlighted = decode_document(
            &pal_doc,
            &PreviewOptions {
                highlight_palette_index: Some(8),
                ..Default::default()
            },
        )
        .unwrap();
        assert_ne!(normal.image.pixels, highlighted.image.pixels);

        let trans = decode_document(
            &pal_doc,
            &PreviewOptions {
                highlight_transparent: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_ne!(normal.image.pixels, trans.image.pixels);

        // Corrupt APNG sequence number & frame count mismatch -> validator detects both
        let mut apng = generate_sample_png("bouncing_apng").unwrap();
        let second_fctl_id = apng
            .chunks_of_type(ChunkType::FCTL)
            .nth(1)
            .unwrap()
            .id;
        // Change seq from 1 to 99 with valid CRC
        let mut new_data = apng.chunk_by_id(second_fctl_id).unwrap().data.clone();
        new_data[0..4].copy_from_slice(&99u32.to_be_bytes());
        apng.replace_chunk_data(second_fctl_id, new_data, true).unwrap();
        let issues = validate_document(&apng);
        assert!(issues.iter().any(|i| i.code == "APNG_BAD_SEQUENCE"));

        // Strip trailing data & fix signature helpers
        let mut fl = generate_sample_png("forensics_lab").unwrap();
        let removed = fl.strip_trailing_data();
        assert!(!removed.is_empty());
        assert!(fl.trailing_data.is_empty());
        fl.signature = [0; 8];
        fl.signature_valid = false;
        fl.fix_signature();
        assert!(fl.signature_valid);
        assert_eq!(fl.signature, PNG_SIGNATURE);
    }

    #[test]
    fn untrusted_inputs_invalid_bit_depth_and_zlib_bomb_are_safe() {
        // 1. Indexed PNG with bit_depth=64 + valid PLTE must not panic on shift overflow in validator
        let ihdr = IhdrInfo {
            width: 4,
            height: 4,
            bit_depth: 64,
            color_type: ColorType::Indexed,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        let mut doc = PngDocument::new_empty();
        doc.insert_chunk(0, ChunkType::IHDR, ihdr.to_bytes().to_vec())
            .unwrap();
        doc.insert_chunk(1, ChunkType::PLTE, vec![10, 20, 30, 40, 50, 60])
            .unwrap();
        doc.insert_chunk(2, ChunkType::IDAT, compress_zlib(&[0, 0, 0, 0]))
            .unwrap();
        doc.insert_chunk(3, ChunkType::IEND, vec![]).unwrap();

        let issues = validate_document(&doc);
        assert!(issues.iter().any(|i| i.code == "IHDR_INVALID_BIT_DEPTH"));

        // 2. decode_idat_stream rejects invalid IHDR fields directly (bit_depth, compression, filter, interlace)
        let err = decode_idat_stream(&ihdr, &compress_zlib(&[0, 0]), None, None, true)
            .expect_err("bit_depth=64 must fail");
        assert!(matches!(err, CoreError::InvalidIhdr(_)));

        let bad_bd3 = IhdrInfo {
            width: 2,
            height: 2,
            bit_depth: 3,
            color_type: ColorType::Indexed,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        assert!(matches!(
            decode_idat_stream(&bad_bd3, &compress_zlib(&[0, 0]), None, None, true),
            Err(CoreError::InvalidIhdr(_))
        ));

        let bad_interlace = IhdrInfo {
            width: 2,
            height: 2,
            bit_depth: 8,
            color_type: ColorType::Rgba,
            compression: 0,
            filter: 0,
            interlace: 2,
        };
        assert!(matches!(
            decode_idat_stream(&bad_interlace, &compress_zlib(&[0; 18]), None, None, true),
            Err(CoreError::InvalidIhdr(_))
        ));

        // 3. Zlib bomb: 1x1 RGBA (expected_raw_len = 5) fed a 4 MiB zero stream must stay capped & warn!
        let tiny_ihdr = IhdrInfo {
            width: 1,
            height: 1,
            bit_depth: 8,
            color_type: ColorType::Rgba,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        let bomb_zlib = compress_zlib(&vec![0u8; 4 * 1024 * 1024]);
        let res = decode_idat_stream(&tiny_ihdr, &bomb_zlib, None, None, true).unwrap();
        assert_eq!(res.image.pixels.len(), 4);
        assert!(
            res.warnings.iter().any(|w| w.contains("exceeded expected size")),
            "expected oversized stream warning, got {:?}",
            res.warnings
        );
    }

    #[test]
    fn order_faithful_streaming_decoder_handles_trns_gama_bkgd_plte_after_idat() {
        // 1. Indexed PNG: moving tRNS after IDAT disables transparency & emits OrderEffectNote
        let pal_doc = generate_sample_png("pixel_palette").unwrap();
        let baseline = decode_document(&pal_doc, &PreviewOptions::default()).unwrap();
        assert!(baseline.order_notes.is_empty());
        assert_eq!(baseline.image.get_pixel(0, 0).unwrap()[3], 0); // corner uses index 0 -> transparent

        let mut trns_after = pal_doc.clone();
        let trns_idx = trns_after
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::TRNS)
            .unwrap();
        let idat_idx = trns_after
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::IDAT)
            .unwrap();
        trns_after.move_chunk(trns_idx, idat_idx).unwrap();
        let dec_trns_after = decode_document(&trns_after, &PreviewOptions::default()).unwrap();
        assert!(dec_trns_after.trns_raw.is_none());
        assert_eq!(dec_trns_after.image.get_pixel(0, 0).unwrap()[3], 255); // now opaque!
        assert!(dec_trns_after
            .order_notes
            .iter()
            .any(|n| n.is_error && n.chunk_type == Some(ChunkType::TRNS)));

        // Moving tRNS before PLTE also invalidates it on Indexed PNG
        let mut trns_before_plte = pal_doc.clone();
        let t_idx = trns_before_plte
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::TRNS)
            .unwrap();
        let p_idx = trns_before_plte
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::PLTE)
            .unwrap();
        trns_before_plte.move_chunk(t_idx, p_idx).unwrap();
        let dec_tbp = decode_document(&trns_before_plte, &PreviewOptions::default()).unwrap();
        assert!(dec_tbp.trns_raw.is_none());
        assert_eq!(dec_tbp.image.get_pixel(0, 0).unwrap()[3], 255);
        assert!(dec_tbp
            .order_notes
            .iter()
            .any(|n| n.is_error && n.chunk_type == Some(ChunkType::TRNS)));

        // 2. Moving PLTE after IDAT switches to raw grayscale index fallback + OrderEffectNote
        let mut plte_after = pal_doc.clone();
        let plte_idx = plte_after
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::PLTE)
            .unwrap();
        let idat_idx = plte_after
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::IDAT)
            .unwrap();
        plte_after.move_chunk(plte_idx, idat_idx).unwrap();
        let dec_plte_after = decode_document(&plte_after, &PreviewOptions::default()).unwrap();
        assert!(dec_plte_after.palette_rgb.is_none());
        assert!(dec_plte_after
            .order_notes
            .iter()
            .any(|n| n.is_error && n.chunk_type == Some(ChunkType::PLTE)));
        // Every pixel must be grayscale (R == G == B) and visibly distinct from colorful baseline
        for px in dec_plte_after.image.pixels.chunks_exact(4) {
            assert_eq!(px[0], px[1]);
            assert_eq!(px[1], px[2]);
        }
        assert_ne!(dec_plte_after.image.pixels, baseline.image.pixels);

        // 3. Moving gAMA after IDAT disables brightness shift + emits OrderEffectNote
        let studio_bright = apply_preset_block_to_doc(
            &generate_sample_png("studio_demo").unwrap(),
            PresetBlockKind::BrighterGamma,
            None,
        );
        let bright_dec = decode_document(&studio_bright, &PreviewOptions::default()).unwrap();
        assert!(bright_dec.gamma.is_some());

        let mut gama_after = studio_bright.clone();
        let g_idx = gama_after
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::GAMA)
            .unwrap();
        let d_idx = gama_after
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::IDAT)
            .unwrap();
        gama_after.move_chunk(g_idx, d_idx).unwrap();
        let dec_gama_after = decode_document(&gama_after, &PreviewOptions::default()).unwrap();
        assert!(dec_gama_after.gamma.is_none());
        assert_ne!(bright_dec.image.pixels, dec_gama_after.image.pixels);
        assert!(dec_gama_after
            .order_notes
            .iter()
            .any(|n| n.is_error && n.chunk_type == Some(ChunkType::GAMA)));

        // 4. Moving bKGD after IDAT disables background matte + emits OrderEffectNote
        let studio = generate_sample_png("studio_demo").unwrap();
        let bkgd_opts = PreviewOptions {
            apply_bkgd: true,
            ..Default::default()
        };
        let with_bkgd = decode_document(&studio, &bkgd_opts).unwrap();
        assert_eq!(with_bkgd.image.get_pixel(0, 0).unwrap()[3], 255);

        let mut bkgd_after = studio.clone();
        let b_idx = bkgd_after
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::BKGD)
            .unwrap();
        let d_idx = bkgd_after
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::IDAT)
            .unwrap();
        bkgd_after.move_chunk(b_idx, d_idx).unwrap();
        let dec_bkgd_after = decode_document(&bkgd_after, &bkgd_opts).unwrap();
        assert!(dec_bkgd_after.bkgd_rgb.is_none());
        assert_eq!(dec_bkgd_after.image.get_pixel(0, 0).unwrap()[3], 0);
        assert!(dec_bkgd_after
            .order_notes
            .iter()
            .any(|n| n.is_error && n.chunk_type == Some(ChunkType::BKGD)));
    }

    #[test]
    fn order_faithful_decoder_handles_idat_after_iend_swapped_idat_and_non_contiguous_idat() {
        let mut doc = generate_sample_png("studio_demo").unwrap();
        // Split IDAT into 6+ chunks so partial recovery & swaps have plenty of rows
        let split_ids = doc.split_idat_chunks(4096).unwrap();
        assert!(split_ids.len() >= 4, "expected >= 4 IDAT chunks, got {}", split_ids.len());

        // 1. Non-contiguous IDAT (insert tEXt between IDAT #0 and IDAT #1)
        let mut non_contig = doc.clone();
        let first_idat_idx = non_contig
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::IDAT)
            .unwrap();
        non_contig
            .insert_chunk(first_idat_idx + 1, ChunkType::TEXT, b"Note\0Mid".to_vec())
            .unwrap();
        let dec_nc = decode_document(&non_contig, &PreviewOptions::default()).unwrap();
        assert!(dec_nc.partial_rows.is_none());
        assert!(dec_nc
            .order_notes
            .iter()
            .any(|n| n.is_error && n.chunk_type == Some(ChunkType::IDAT)));

        // 2. Move the last two IDAT chunks after IEND -> partial_rows + IEND & IDAT notes!
        let mut after_iend = doc.clone();
        let last_two: Vec<ChunkId> = split_ids[split_ids.len() - 2..].to_vec();
        for cid in last_two {
            let from = after_iend.chunk_index_by_id(cid).unwrap();
            let last_slot = after_iend.chunks.len() - 1;
            after_iend.move_chunk(from, last_slot).unwrap();
        }
        let dec_trunc = decode_document(&after_iend, &PreviewOptions::default()).unwrap();
        let (rec, total) = dec_trunc
            .partial_rows
            .expect("moving trailing IDATs after IEND must yield partial_rows");
        assert!(rec >= 1 && rec < total, "unexpected partial_rows: ({rec}, {total})");
        assert!(dec_trunc
            .order_notes
            .iter()
            .any(|n| n.is_error && n.chunk_type == Some(ChunkType::IEND)));
        assert!(dec_trunc
            .order_notes
            .iter()
            .any(|n| n.is_error && n.chunk_type == Some(ChunkType::IDAT)));

        // 3. Swap IDAT #1 and IDAT #2 (keeping IDAT #0 first -> zlib header valid, mid-stream break)
        let mut swapped_mid = doc.clone();
        let idx1 = swapped_mid.chunk_index_by_id(split_ids[1]).unwrap();
        let idx2 = swapped_mid.chunk_index_by_id(split_ids[2]).unwrap();
        swapped_mid.chunks.swap(idx1, idx2);
        let dec_swapped = decode_document(&swapped_mid, &PreviewOptions::default()).unwrap();
        let (rec2, total2) = dec_swapped
            .partial_rows
            .expect("swapping middle IDATs should recover partial rows from IDAT #0");
        assert!(rec2 >= 1 && rec2 < total2, "unexpected partial_rows: ({rec2}, {total2})");
        assert!(dec_swapped
            .order_notes
            .iter()
            .any(|n| n.is_error && n.chunk_type == Some(ChunkType::IDAT)));

        // 4. Swap IDAT #0 and IDAT #1 (loses zlib header 78 .. -> DecompressionFailed)
        let mut swapped_head = doc.clone();
        let idx0 = swapped_head.chunk_index_by_id(split_ids[0]).unwrap();
        let idx1 = swapped_head.chunk_index_by_id(split_ids[1]).unwrap();
        swapped_head.chunks.swap(idx0, idx1);
        let err = decode_document(&swapped_head, &PreviewOptions::default())
            .expect_err("losing zlib header must return DecompressionFailed");
        assert!(matches!(err, CoreError::DecompressionFailed(_)));
    }

    #[test]
    fn non_destructive_chunk_muting_via_disabled_chunk_ids() {
        let pal_doc = generate_sample_png("pixel_palette").unwrap();
        let baseline = decode_document(&pal_doc, &PreviewOptions::default()).unwrap();

        // Mute tRNS -> transparent corner becomes opaque
        let trns_id = pal_doc.first_chunk(ChunkType::TRNS).unwrap().id;
        let muted_trns = decode_document(
            &pal_doc,
            &PreviewOptions {
                disabled_chunk_ids: vec![trns_id],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(baseline.image.get_pixel(0, 0).unwrap()[3], 0);
        assert_eq!(muted_trns.image.get_pixel(0, 0).unwrap()[3], 255);
        assert!(muted_trns
            .order_notes
            .iter()
            .any(|n| n.chunk_type == Some(ChunkType::TRNS)));

        // Mute PLTE -> grayscale fallback + error note
        let plte_id = pal_doc.first_chunk(ChunkType::PLTE).unwrap().id;
        let muted_plte = decode_document(
            &pal_doc,
            &PreviewOptions {
                disabled_chunk_ids: vec![plte_id],
                ..Default::default()
            },
        )
        .unwrap();
        assert!(muted_plte.palette_rgb.is_none());
        assert!(muted_plte
            .order_notes
            .iter()
            .any(|n| n.is_error && n.chunk_type == Some(ChunkType::PLTE)));
        for px in muted_plte.image.pixels.chunks_exact(4) {
            assert_eq!(px[0], px[1]);
            assert_eq!(px[1], px[2]);
        }

        // Mute gAMA -> removes brightness curve
        let bright_doc = apply_preset_block_to_doc(
            &generate_sample_png("studio_demo").unwrap(),
            PresetBlockKind::BrighterGamma,
            None,
        );
        let bright_dec = decode_document(&bright_doc, &PreviewOptions::default()).unwrap();
        let gama_id = bright_doc.first_chunk(ChunkType::GAMA).unwrap().id;
        let muted_gama = decode_document(
            &bright_doc,
            &PreviewOptions {
                disabled_chunk_ids: vec![gama_id],
                ..Default::default()
            },
        )
        .unwrap();
        assert!(muted_gama.gamma.is_none());
        assert_ne!(bright_dec.image.pixels, muted_gama.image.pixels);

        // Mute IHDR -> MissingIhdr
        let ihdr_id = pal_doc.first_chunk(ChunkType::IHDR).unwrap().id;
        assert!(matches!(
            decode_document(
                &pal_doc,
                &PreviewOptions {
                    disabled_chunk_ids: vec![ihdr_id],
                    ..Default::default()
                }
            ),
            Err(CoreError::MissingIhdr)
        ));
    }

    #[test]
    fn preset_blocks_cover_all_seven_kinds_color_types_and_exact_insert_index() {
        let specs = list_preset_blocks();
        assert_eq!(specs.len(), 7);

        let studio = generate_sample_png("studio_demo").unwrap(); // RGBA 8-bit
        let indexed = generate_sample_png("pixel_palette").unwrap(); // Indexed 8-bit

        // Build a Grayscale 8-bit PNG to verify 2-byte bKGD adaptation
        let gray_ihdr = IhdrInfo {
            width: 2,
            height: 2,
            bit_depth: 8,
            color_type: ColorType::Grayscale,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        let mut gray_doc = PngDocument::new_empty();
        gray_doc
            .insert_chunk(0, ChunkType::IHDR, gray_ihdr.to_bytes().to_vec())
            .unwrap();
        gray_doc
            .insert_chunk(1, ChunkType::IDAT, compress_zlib(&[0, 50, 100, 0, 150, 200]))
            .unwrap();
        gray_doc.insert_chunk(2, ChunkType::IEND, vec![]).unwrap();

        // Check bKGD payload adaptation across color types
        let cream_rgba = build_preset_chunk(PresetBlockKind::CreamBkgd, &studio);
        assert!(cream_rgba.crc_valid);
        assert_eq!(cream_rgba.data, vec![0, 251, 0, 247, 0, 240]);

        let charcoal_gray = build_preset_chunk(PresetBlockKind::CharcoalBkgd, &gray_doc);
        assert!(charcoal_gray.crc_valid);
        assert_eq!(charcoal_gray.data.len(), 2);

        let cream_idx = build_preset_chunk(PresetBlockKind::CreamBkgd, &indexed);
        assert!(cream_idx.crc_valid);
        assert_eq!(cream_idx.data.len(), 1);
        assert_eq!(cream_idx.data[0], 0); // palette[0] is [248, 244, 238], closest to [251, 247, 240]!

        // Apply every preset block with auto-legal placement (`None`) -> 0 validation errors!
        for spec in &specs {
            for doc in [&studio, &indexed, &gray_doc] {
                let updated = apply_preset_block_to_doc(doc, spec.kind, None);
                let errors: Vec<_> = validate_document(&updated)
                    .into_iter()
                    .filter(|i| i.severity == ValidationSeverity::Error)
                    .collect();
                assert!(
                    errors.is_empty(),
                    "preset {:?} introduced validation errors: {:?}",
                    spec.kind,
                    errors
                );
                // Must still decode cleanly
                let decoded = decode_document(&updated, &PreviewOptions::default()).unwrap();
                assert!(decoded.order_notes.is_empty());
            }
        }

        // Verify brighter vs deeper gamma visibly differ in brightness
        let brighter_doc = apply_preset_block_to_doc(&studio, PresetBlockKind::BrighterGamma, None);
        let deeper_doc = apply_preset_block_to_doc(&studio, PresetBlockKind::DeeperGamma, None);
        let b_dec = decode_document(&brighter_doc, &PreviewOptions::default()).unwrap();
        let d_dec = decode_document(&deeper_doc, &PreviewOptions::default()).unwrap();
        assert_eq!(b_dec.gamma, Some(0.65));
        assert_eq!(d_dec.gamma, Some(0.35));
        let sum_b: u64 = b_dec.image.pixels.iter().map(|&v| v as u64).sum();
        let sum_d: u64 = d_dec.image.pixels.iter().map(|&v| v as u64).sum();
        assert!(sum_b > sum_d, "BrighterGamma must be brighter than DeeperGamma");

        // Verify Print300Dpi & WatermarkText content
        let print_doc = apply_preset_block_to_doc(&studio, PresetBlockKind::Print300Dpi, None);
        let p_dec = decode_document(&print_doc, &PreviewOptions::default()).unwrap();
        assert_eq!(p_dec.phys, Some((11_811, 11_811, 1)));

        let wm_doc = apply_preset_block_to_doc(&studio, PresetBlockKind::WatermarkText, None);
        assert!(wm_doc
            .chunks_of_type(ChunkType::TEXT)
            .any(|c| c.data == b"Comment\0Created with LovelyPNG Studio"));

        // Verify explicit `insert_index = Some(idx)` drops after IDAT for live order testing
        let idat_pos = gray_doc
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::IDAT)
            .unwrap();
        let post_idat_gamma =
            apply_preset_block_to_doc(&gray_doc, PresetBlockKind::BrighterGamma, Some(idat_pos + 1));
        assert_eq!(post_idat_gamma.chunks[idat_pos + 1].chunk_type, ChunkType::GAMA);
        let dec_post = decode_document(&post_idat_gamma, &PreviewOptions::default()).unwrap();
        assert!(dec_post.gamma.is_none());
        assert!(dec_post
            .order_notes
            .iter()
            .any(|n| n.is_error && n.chunk_type == Some(ChunkType::GAMA)));

        // Verify explicit `Some(idx)` on `studio_demo` (which already contains `gAMA` and `bKGD`):
        // singleton presets must replace existing same-type chunks without shadowing or duplicates,
        // both before IDAT and after IDAT, while `WatermarkText` remains repeatable!
        assert!(studio.first_chunk(ChunkType::GAMA).is_some());
        assert!(studio.first_chunk(ChunkType::BKGD).is_some());
        let studio_idat = studio
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::IDAT)
            .unwrap();
        let studio_gama = studio
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::GAMA)
            .unwrap();

        // 1) Drop BrighterGamma at a slot AFTER existing gAMA but BEFORE IDAT:
        //    must replace old gAMA (count == 1, 0 errors) and actually brighten (gamma == 0.65)!
        let pre_idat_slot = (studio_gama + 2).min(studio_idat);
        let studio_pre =
            apply_preset_block_to_doc(&studio, PresetBlockKind::BrighterGamma, Some(pre_idat_slot));
        assert_eq!(studio_pre.chunks_of_type(ChunkType::GAMA).count(), 1);
        assert!(
            validate_document(&studio_pre)
                .iter()
                .all(|i| i.severity != ValidationSeverity::Error),
            "pre-IDAT singleton drop should have 0 validation errors"
        );
        let dec_studio_pre = decode_document(&studio_pre, &PreviewOptions::default()).unwrap();
        assert_eq!(dec_studio_pre.gamma, Some(0.65));
        assert!(dec_studio_pre.order_notes.is_empty());

        // 2) Drop BrighterGamma AFTER IDAT on `studio_demo`:
        //    old pre-IDAT gAMA is removed so the post-IDAT preset is NOT shadowed -> gamma == None + order note!
        let studio_post = apply_preset_block_to_doc(
            &studio,
            PresetBlockKind::BrighterGamma,
            Some(studio_idat + 1),
        );
        assert_eq!(studio_post.chunks_of_type(ChunkType::GAMA).count(), 1);
        let new_gama_pos = studio_post
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::GAMA)
            .unwrap();
        let new_idat_pos = studio_post
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::IDAT)
            .unwrap();
        assert!(new_gama_pos > new_idat_pos);
        let dec_studio_post = decode_document(&studio_post, &PreviewOptions::default()).unwrap();
        assert!(dec_studio_post.gamma.is_none());
        assert!(dec_studio_post
            .order_notes
            .iter()
            .any(|n| n.is_error && n.chunk_type == Some(ChunkType::GAMA)));

        // 3) Drop CharcoalBkgd before & after IDAT on `studio_demo` (which already has bKGD):
        let studio_bkgd_pre =
            apply_preset_block_to_doc(&studio, PresetBlockKind::CharcoalBkgd, Some(studio_idat));
        assert_eq!(studio_bkgd_pre.chunks_of_type(ChunkType::BKGD).count(), 1);
        let dec_bkgd_pre = decode_document(&studio_bkgd_pre, &PreviewOptions::default()).unwrap();
        assert_eq!(dec_bkgd_pre.bkgd_rgb, Some([24, 28, 36]));

        let studio_bkgd_post = apply_preset_block_to_doc(
            &studio,
            PresetBlockKind::CharcoalBkgd,
            Some(studio_idat + 1),
        );
        assert_eq!(studio_bkgd_post.chunks_of_type(ChunkType::BKGD).count(), 1);
        let dec_bkgd_post = decode_document(&studio_bkgd_post, &PreviewOptions::default()).unwrap();
        assert!(dec_bkgd_post.bkgd_rgb.is_none());
        assert!(dec_bkgd_post
            .order_notes
            .iter()
            .any(|n| n.is_error && n.chunk_type == Some(ChunkType::BKGD)));

        // 4) WatermarkText remains repeatable when dropped with `Some(idx)`
        let orig_text_count = studio.chunks_of_type(ChunkType::TEXT).count();
        let studio_wm_slot =
            apply_preset_block_to_doc(&studio, PresetBlockKind::WatermarkText, Some(studio_idat + 1));
        assert_eq!(
            studio_wm_slot.chunks_of_type(ChunkType::TEXT).count(),
            orig_text_count + 1
        );
    }

    #[test]
    fn transfer_chunk_to_doc_recolors_plte_copies_metadata_and_rejects_ihdr_iend() {
        let tab_a = generate_sample_png("pixel_palette").unwrap();
        let mut tab_b = generate_sample_png("pixel_palette").unwrap();

        // Build an inverted palette chunk in Tab A's source chunk
        let mut custom_plte = tab_a.first_chunk(ChunkType::PLTE).unwrap().clone();
        for b in &mut custom_plte.data {
            *b = 255u8.saturating_sub(*b);
        }

        let before_b = decode_document(&tab_b, &PreviewOptions::default()).unwrap();
        let (recolored_b, zh, en) = transfer_chunk_to_doc(&custom_plte, &tab_b).unwrap();
        assert!(!zh.is_empty() && !en.is_empty());
        assert!(validate_document(&recolored_b)
            .iter()
            .all(|i| i.severity != ValidationSeverity::Error));
        let after_b = decode_document(&recolored_b, &PreviewOptions::default()).unwrap();
        assert_ne!(before_b.image.pixels, after_b.image.pixels);

        // Transfer gAMA and tEXt across documents
        let bright_chunk = build_preset_chunk(PresetBlockKind::BrighterGamma, &tab_b);
        let (with_gamma, _, _) = transfer_chunk_to_doc(&bright_chunk, &recolored_b).unwrap();
        assert!(validate_document(&with_gamma)
            .iter()
            .all(|i| i.severity != ValidationSeverity::Error));
        let dec_g = decode_document(&with_gamma, &PreviewOptions::default()).unwrap();
        assert_eq!(dec_g.gamma, Some(0.65));

        let text_chunk = build_preset_chunk(PresetBlockKind::WatermarkText, &tab_b);
        let (with_text, _, _) = transfer_chunk_to_doc(&text_chunk, &with_gamma).unwrap();
        let iend_idx = with_text
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::IEND)
            .unwrap();
        assert_eq!(with_text.chunks[iend_idx - 1].chunk_type, ChunkType::TEXT);

        // Reject IHDR and IEND transfers cleanly
        let ihdr_chunk = tab_a.first_chunk(ChunkType::IHDR).unwrap();
        let iend_chunk = tab_a.first_chunk(ChunkType::IEND).unwrap();
        assert!(matches!(
            transfer_chunk_to_doc(ihdr_chunk, &tab_b),
            Err(CoreError::InvalidChunkData(_))
        ));
        assert!(matches!(
            transfer_chunk_to_doc(iend_chunk, &tab_b),
            Err(CoreError::InvalidChunkData(_))
        ));

        // Transferring tRNS into a doc with PLTE keeps tRNS after PLTE and before IDAT
        let trns_chunk = tab_a.first_chunk(ChunkType::TRNS).unwrap().clone();
        let old_trns_id = tab_b.first_chunk(ChunkType::TRNS).unwrap().id;
        tab_b.remove_chunk(old_trns_id).unwrap();
        let (with_trns, _, _) = transfer_chunk_to_doc(&trns_chunk, &tab_b).unwrap();
        let plte_i = with_trns
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::PLTE)
            .unwrap();
        let trns_i = with_trns
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::TRNS)
            .unwrap();
        let idat_i = with_trns
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::IDAT)
            .unwrap();
        assert!(plte_i < trns_i && trns_i < idat_i);
    }

    #[test]
    fn fast_preview_matches_full_decode_and_downscales_large_images() {
        let studio = generate_sample_png("studio_demo").unwrap();
        let base_out = decode_document(&studio, &PreviewOptions::default()).unwrap();

        // 1. Adding BrighterGamma + CreamBkgd on neutral base hits fast path & matches full decode pixel-exact!
        let modified = apply_preset_block_to_doc(&studio, PresetBlockKind::BrighterGamma, None);
        let opts = PreviewOptions {
            apply_bkgd: true,
            ..Default::default()
        };
        let full = decode_document(&modified, &opts).unwrap();
        let fast =
            decode_document_fast_preview(&modified, &opts, Some((&studio, &base_out)), 1024)
                .unwrap();
        assert_eq!(fast.image, full.image);
        assert_eq!(fast.gamma, full.gamma);
        assert_eq!(fast.bkgd_rgb, full.bkgd_rgb);
        assert_eq!(fast.order_notes, full.order_notes);

        // 2. Splitting IDAT still hits fast path & matches pixel-exact
        let mut split_doc = studio.clone();
        split_doc.split_idat_chunks(2048).unwrap();
        let fast_split = decode_document_fast_preview(
            &split_doc,
            &PreviewOptions::default(),
            Some((&studio, &base_out)),
            1024,
        )
        .unwrap();
        assert_eq!(fast_split.image, base_out.image);

        // 3. Moving tRNS after IDAT invalidates fast-path pixel match and yields exact opaque result
        let pal_doc = generate_sample_png("pixel_palette").unwrap();
        let pal_base = decode_document(&pal_doc, &PreviewOptions::default()).unwrap();
        let mut pal_no_trns = pal_doc.clone();
        let t_idx = pal_no_trns
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::TRNS)
            .unwrap();
        let d_idx = pal_no_trns
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::IDAT)
            .unwrap();
        pal_no_trns.move_chunk(t_idx, d_idx).unwrap();
        let full_no_trns = decode_document(&pal_no_trns, &PreviewOptions::default()).unwrap();
        let fast_no_trns = decode_document_fast_preview(
            &pal_no_trns,
            &PreviewOptions::default(),
            Some((&pal_doc, &pal_base)),
            1024,
        )
        .unwrap();
        assert_eq!(fast_no_trns.image, full_no_trns.image);
        assert_eq!(fast_no_trns.order_notes, full_no_trns.order_notes);

        // 4. Downscale large >1.5M pixel image cleanly (1600x1000 = 1.6M px -> max_dim 400 -> 400x250)
        let big_w = 1600u32;
        let big_h = 1000u32;
        let big_ihdr = IhdrInfo {
            width: big_w,
            height: big_h,
            bit_depth: 8,
            color_type: ColorType::Grayscale,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        // Fast all-120 grayscale scanlines -> compresses to tiny zlib in <5ms
        let mut raw = Vec::with_capacity((big_h as usize) * (big_w as usize + 1));
        for _ in 0..big_h {
            raw.push(0);
            raw.resize(raw.len() + big_w as usize, 120);
        }
        let mut big_doc = PngDocument::new_empty();
        big_doc
            .insert_chunk(0, ChunkType::IHDR, big_ihdr.to_bytes().to_vec())
            .unwrap();
        big_doc
            .insert_chunk(1, ChunkType::IDAT, compress_zlib(&raw))
            .unwrap();
        big_doc.insert_chunk(2, ChunkType::IEND, vec![]).unwrap();

        let big_base = decode_document(&big_doc, &PreviewOptions::default()).unwrap();
        assert_eq!((big_base.image.width, big_base.image.height), (1600, 1000));

        let big_bright =
            apply_preset_block_to_doc(&big_doc, PresetBlockKind::BrighterGamma, None);
        let fast_big = decode_document_fast_preview(
            &big_bright,
            &PreviewOptions::default(),
            Some((&big_doc, &big_base)),
            400,
        )
        .unwrap();
        assert_eq!((fast_big.image.width, fast_big.image.height), (400, 250));
        // Gamma 0.65 lifts 120 -> visibly brighter (> 120)!
        assert!(fast_big.image.get_pixel(200, 125).unwrap()[0] > 120);

        // Direct downscale_rgba_fast sanity check
        let small = downscale_rgba_fast(&big_base.image, 320);
        assert_eq!((small.width, small.height), (320, 200));
        assert_eq!(small.get_pixel(10, 10), Some([120, 120, 120, 255]));
    }
}
