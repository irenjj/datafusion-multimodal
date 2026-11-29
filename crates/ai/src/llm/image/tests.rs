// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use bytes::Bytes;
use datafusion_common::DataFusionError;
use jpeg_decoder::{Decoder, ImageInfo, PixelFormat};
use jpeg_encoder::{ColorType, Encoder};

use super::*;

const LIMIT: u64 = 32 << 20;
const PNG: &[u8] = include_bytes!("../../../tests/fixtures/vision.png");
const JPEG: &[u8] = include_bytes!("../../../tests/fixtures/vision.jpeg");
const GIF: &[u8] = include_bytes!("../../../tests/fixtures/vision.gif");
const WEBP: &[u8] = include_bytes!("../../../tests/fixtures/vision.webp");
pub(super) const PANIC_SUFFIX: &[u8] = b"df test: panic during JPEG decode";

fn media(bytes: &[u8]) -> ResolvedMedia {
    ResolvedMedia {
        bytes: Bytes::copy_from_slice(bytes),
        mime: None,
        etag: None,
    }
}

fn prepare(
    media: &mut ResolvedMedia,
    edge: u32,
    limit: u64,
    fallback: ImageResizeFallback,
) -> Result<()> {
    prepare_image(
        media,
        edge,
        limit,
        fallback,
        ImageOutputFormat::Preserve,
        85,
    )
}

fn zlib(bytes: &[u8]) -> Vec<u8> {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
    encoder.write_all(bytes).unwrap();
    encoder.finish().unwrap()
}

fn png_with_chunks(
    (width, height): (u32, u32),
    color: PngColor,
    depth: u8,
    interlace: u8,
    chunks: &[(&[u8; 4], &[u8])],
) -> Vec<u8> {
    let mut png = PNG_SIGNATURE.to_vec();
    let mut ihdr = [0; 13];
    ihdr[..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8..].copy_from_slice(&[depth, color as u8, 0, 0, interlace]);
    append_png_chunk(&mut png, b"IHDR", &ihdr);
    for (kind, data) in chunks {
        append_png_chunk(&mut png, kind, data);
    }
    append_png_chunk(&mut png, b"IEND", &[]);
    png
}

fn png_with_rows(width: u32, height: u32, color: PngColor, rows: &[u8]) -> Vec<u8> {
    png_with_chunks((width, height), color, 8, 0, &[(b"IDAT", &zlib(rows))])
}

fn assert_exec_error(bytes: &[u8], limit: u64, expected: &str) {
    let error = prepare(
        &mut media(bytes),
        16,
        limit,
        ImageResizeFallback::Passthrough,
    )
    .unwrap_err();
    assert!(
        matches!(error, DataFusionError::Execution(ref detail) if detail.contains(expected)),
        "{error}"
    );
}

type DecodedPng = ((usize, usize), PngColor, Vec<Vec<u8>>);

fn decode(bytes: &[u8]) -> Result<DecodedPng> {
    let ImageDecision::Png(png) = inspect(bytes, LIMIT)? else {
        panic!("expected a supported PNG");
    };
    let mut rows = png.rows();
    let pixels = (0..png.raster.height)
        .map(|_| rows.read(true).map(<[u8]>::to_vec))
        .collect::<Result<_>>()?;
    rows.finish()?;
    Ok((
        (png.raster.width, png.raster.height),
        png.raster.color,
        pixels,
    ))
}

#[test]
fn recognizes_image_formats_and_rejects_invalid_headers() -> Result<()> {
    let mut png = media(PNG);
    let original = png.bytes.as_ptr();
    prepare(&mut png, 33, LIMIT, ImageResizeFallback::Error)?;
    assert_eq!(png.mime.as_deref(), Some(PNG_MIME));
    assert_eq!(png.bytes.as_ref(), PNG);
    assert_eq!(png.bytes.as_ptr(), original);

    for (bytes, mime) in [
        (JPEG, "image/jpeg"),
        (GIF, "image/gif"),
        (WEBP, "image/webp"),
    ] {
        let mut media = media(bytes);
        prepare(&mut media, 16, LIMIT, ImageResizeFallback::Passthrough)?;
        assert_eq!(media.mime.as_deref(), Some(mime));
        assert_eq!(media.bytes.as_ref(), bytes);
        for end in [0, 7, 8, bytes.len() - 1] {
            assert!(inspect(&bytes[..end], LIMIT).is_err());
        }
    }
    assert_exec_error(b"", LIMIT, "truncated");
    assert_exec_error(&PNG[..7], LIMIT, "truncated");
    assert_exec_error(b"not an image", LIMIT, "unknown image format");

    let mut gif = GIF.to_vec();
    gif[6..8].fill(0);
    assert_exec_error(&gif, LIMIT, "image dimensions");
    let mut jpeg = JPEG.to_vec();
    let sof = jpeg
        .windows(2)
        .position(|pair| pair == b"\xff\xc0")
        .unwrap();
    jpeg[sof + 5..sof + 7].fill(0);
    assert_exec_error(&jpeg, LIMIT, "image dimensions");
    assert_exec_error(WEBP, 5, "image dimensions");
    Ok(())
}

#[test]
fn rejects_corrupt_png_structure_and_crc() {
    let mut bad_length = PNG_SIGNATURE.to_vec();
    append_png_chunk(&mut bad_length, b"IHDR", &[0; 12]);
    assert_exec_error(&bad_length, LIMIT, "IHDR length");

    let mut bad_crc = PNG.to_vec();
    bad_crc[32] ^= 1;
    assert_exec_error(&bad_crc, LIMIT, "CRC");

    let mut bad_chunk_length = PNG.to_vec();
    bad_chunk_length[33..37].copy_from_slice(&u32::MAX.to_be_bytes());
    assert_exec_error(&bad_chunk_length, LIMIT, "chunk length");

    let mut bad_idat_crc = PNG.to_vec();
    bad_idat_crc[50] ^= 1;
    assert_exec_error(&bad_idat_crc, LIMIT, "CRC");
    for end in [8, 18, 32, PNG.len() - 1] {
        assert_exec_error(&PNG[..end], LIMIT, "PNG");
    }

    let payload = zlib(&[0, 1]);
    let split_idat = png_with_chunks(
        (1, 1),
        PngColor::Gray,
        8,
        0,
        &[
            (b"IDAT", &payload[..1]),
            (b"tEXt", b"k\0v"),
            (b"IDAT", &payload[1..]),
        ],
    );
    assert_exec_error(&split_idat, LIMIT, "invalid or unsupported PNG chunk");
}

#[test]
fn rejects_dimensions_and_decoded_byte_limits_before_inflating() {
    for (width, height, limit) in [
        (0, 10, LIMIT),
        (10, 0, LIMIT),
        (8192, 8192, LIMIT),
        (8193, 8192, u64::MAX),
        (65535, 65535, LIMIT),
        (u32::MAX, u32::MAX, u64::MAX),
    ] {
        // Keep IDAT tiny so an attempt to allocate from IHDR would fail this test.
        let bytes = png_with_rows(width, height, PngColor::Gray, &[0, 42]);
        assert_exec_error(&bytes, limit, "image dimensions");
    }
    let rgba = png_with_rows(64, 64, PngColor::Rgba, &[0, 42]);
    assert_exec_error(&rgba, 10000, "decoded pixels exceed max_media_bytes");
}

#[test]
fn rejects_short_long_and_invalid_png_inflation() {
    let short = png_with_rows(1, 1, PngColor::Gray, &[0]);
    assert_exec_error(&short, LIMIT, "shorter than IHDR");
    let long = png_with_rows(1, 1, PngColor::Gray, &[0, 1, 2]);
    assert_exec_error(&long, LIMIT, "longer than IHDR");
    let bomb = png_with_rows(1, 1, PngColor::Gray, &vec![0; 1 << 20]);
    assert_exec_error(&bomb, LIMIT, "longer than IHDR");

    let mut checksum = zlib(&[0, 1]);
    *checksum.last_mut().unwrap() ^= 1;
    let corrupt = png_with_chunks((1, 1), PngColor::Gray, 8, 0, &[(b"IDAT", &checksum)]);
    assert_exec_error(&corrupt, LIMIT, "zlib");

    let mut truncated = zlib(&[0; 16]);
    truncated.pop();
    let truncated =
        png_with_chunks((15, 1), PngColor::Gray, 8, 0, &[(b"IDAT", &truncated)]);
    assert_exec_error(&truncated, LIMIT, "zlib");

    let bad_filter = png_with_rows(1, 1, PngColor::Gray, &[5, 1]);
    assert_exec_error(&bad_filter, LIMIT, "scanline filter");
}

#[test]
fn interlace_follows_fallback_and_sixteen_bit_is_an_error() -> Result<()> {
    // Only the first Adam7 pass has data for a 1x1 image.
    let interlaced =
        png_with_chunks((1, 1), PngColor::Gray, 8, 1, &[(b"IDAT", &zlib(&[0, 1]))]);
    let mut passthrough = media(&interlaced);
    prepare(
        &mut passthrough,
        16,
        LIMIT,
        ImageResizeFallback::Passthrough,
    )?;
    assert_eq!(passthrough.bytes.as_ref(), interlaced);
    let error =
        prepare(&mut passthrough, 16, LIMIT, ImageResizeFallback::Error).unwrap_err();
    assert!(error.to_string().contains("interlaced PNG"));

    let sixteen_bit = png_with_chunks(
        (1, 1),
        PngColor::Gray,
        16,
        0,
        &[(b"IDAT", &zlib(&[0, 0, 1]))],
    );
    assert_exec_error(&sixteen_bit, LIMIT, "bit depth must be 8");
    Ok(())
}

#[test]
fn reverses_all_filters_across_multiple_idat_chunks() -> Result<()> {
    let expected = [
        [1, 218, 2, 31, 53, 68],
        [2, 199, 47, 0, 40, 155],
        [23, 128, 129, 42, 0, 17],
        [31, 89, 1, 60, 7, 155],
        [255, 178, 5, 126, 250, 201],
    ];
    let filtered = [
        [0, 1, 218, 2, 31, 53, 68],
        [1, 2, 199, 47, 254, 97, 108],
        [2, 21, 185, 82, 42, 216, 118],
        [3, 20, 25, 193, 24, 219, 146],
        [4, 224, 89, 4, 127, 161, 46],
    ];
    let payload = zlib(filtered.as_flattened());
    let bytes = png_with_chunks(
        (2, 5),
        PngColor::Rgb,
        8,
        0,
        &[
            (b"IDAT", &[]),
            (b"IDAT", &payload[..1]),
            (b"IDAT", &payload[1..]),
        ],
    );
    let (dimensions, color, pixels) = decode(&bytes)?;
    assert_eq!((dimensions, color), ((2, 5), PngColor::Rgb));
    assert_eq!(pixels, expected);
    Ok(())
}

#[test]
fn resizes_and_round_trips_area_averaged_pixels_and_alpha() -> Result<()> {
    let mut rgb = media(PNG);
    prepare(&mut rgb, 16, LIMIT, ImageResizeFallback::Error)?;
    let (dimensions, color, pixels) = decode(&rgb.bytes)?;
    assert_eq!((dimensions, color), ((16, 8), PngColor::Rgb));
    assert_eq!(&pixels[0][..3], &[2, 4, 1]);
    let mut same = media(PNG);
    prepare(&mut same, 16, LIMIT, ImageResizeFallback::Error)?;
    assert_eq!(rgb.bytes, same.bytes);

    for (color, line, expected) in [
        (PngColor::Gray, &[0, 100, 220][..], &[160][..]),
        (PngColor::GrayAlpha, &[0, 100, 0, 220, 255], &[220, 128]),
        (
            PngColor::Rgba,
            &[0, 255, 0, 0, 0, 40, 60, 80, 128],
            &[40, 60, 80, 64],
        ),
    ] {
        let bytes = png_with_rows(2, 32, color, &line.repeat(32));
        let mut media = media(&bytes);
        prepare(&mut media, 16, LIMIT, ImageResizeFallback::Error)?;
        let (dimensions, actual_color, pixels) = decode(&media.bytes)?;
        assert_eq!((dimensions, actual_color), ((1, 16), color));
        assert!(pixels.iter().all(|pixel| pixel == expected));
    }

    let transparent = png_with_chunks(
        (2, 32),
        PngColor::Gray,
        8,
        0,
        &[
            (b"tRNS", &[0, 100]),
            (b"IDAT", &zlib(&[0, 100, 220].repeat(32))),
        ],
    );
    let mut media = media(&transparent);
    prepare(&mut media, 16, LIMIT, ImageResizeFallback::Error)?;
    let (dimensions, color, pixels) = decode(&media.bytes)?;
    assert_eq!((dimensions, color), ((1, 16), PngColor::GrayAlpha));
    assert!(pixels.iter().all(|pixel| pixel == &[220, 128]));
    Ok(())
}

#[test]
fn large_landscape_and_small_images_keep_aspect_ratio() -> Result<()> {
    let mut scanline = vec![133; 4001];
    scanline[0] = 0;
    let large = png_with_rows(4000, 3000, PngColor::Gray, &scanline.repeat(3000));
    let mut resized = media(&large);
    prepare(&mut resized, 1024, LIMIT, ImageResizeFallback::Error)?;
    let (dimensions, color, pixels) = decode(&resized.bytes)?;
    assert_eq!((dimensions, color), ((1024, 768), PngColor::Gray));
    assert!(pixels.iter().flatten().all(|gray| *gray == 133));

    for (width, height) in [(1000, 500), (1, 1)] {
        let bytes = png_with_rows(
            width,
            height,
            PngColor::Gray,
            &vec![0; ((width + 1) * height) as usize],
        );
        let mut small = media(&bytes);
        let original = small.bytes.as_ptr();
        prepare(&mut small, 1024, LIMIT, ImageResizeFallback::Error)?;
        assert_eq!(small.bytes.as_ref(), bytes);
        assert_eq!(small.bytes.as_ptr(), original);
    }

    let narrow = png_with_rows(1, 128, PngColor::Gray, &[0, 100].repeat(128));
    let mut resized = media(&narrow);
    prepare(&mut resized, 16, LIMIT, ImageResizeFallback::Error)?;
    assert_eq!(decode(&resized.bytes)?.0, (1, 16));
    Ok(())
}

fn fixture_jpeg(
    width: u16,
    height: u16,
    pixels: &[u8],
    color: ColorType,
    progressive: bool,
) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut encoder = Encoder::new(&mut bytes, 90);
    encoder.set_progressive(progressive);
    encoder.encode(pixels, width, height, color).unwrap();
    bytes
}

fn decode_jpeg(bytes: &[u8]) -> (ImageInfo, Vec<u8>) {
    let mut decoder = Decoder::new(bytes);
    let pixels = decoder.decode().unwrap();
    let info = decoder.info().unwrap();
    assert_eq!(
        pixels.len(),
        usize::from(info.width)
            * usize::from(info.height)
            * info.pixel_format.pixel_bytes()
    );
    (info, pixels)
}

#[test]
fn chooses_resize_transcode_or_byte_preservation() -> Result<()> {
    use ImageOutputFormat::{Jpeg, Png, Preserve};
    let large_jpeg = fixture_jpeg(
        33,
        17,
        &[120, 200, 160].repeat(33 * 17),
        ColorType::Rgb,
        false,
    );
    for (bytes, from, width, height) in
        [(PNG, Png, 33, 17), (&large_jpeg[..], Jpeg, 33, 17)]
    {
        for output in [Preserve, Png, Jpeg] {
            for edge in [16, 33] {
                let mut result = media(bytes);
                result.mime = Some("application/octet-stream".into());
                let original = result.bytes.as_ptr();
                prepare_image(
                    &mut result,
                    edge,
                    LIMIT,
                    ImageResizeFallback::Error,
                    output,
                    85,
                )?;
                let to = if output == Preserve { from } else { output };
                assert_eq!(result.bytes.as_ptr() == original, from == to && edge == 33);
                if from == to && edge == 33 {
                    assert_eq!(result.bytes.as_ref(), bytes);
                }
                let dimensions = if to == Jpeg {
                    assert_eq!(result.mime.as_deref(), Some("image/jpeg"));
                    let (jpeg, _) = decode_jpeg(&result.bytes);
                    assert_eq!(jpeg.pixel_format, PixelFormat::RGB24);
                    assert!(result.bytes.windows(2).any(|marker| marker == b"\xff\xc0"));
                    (jpeg.width as usize, jpeg.height as usize)
                } else {
                    assert_eq!(result.mime.as_deref(), Some(PNG_MIME));
                    decode(&result.bytes)?.0
                };
                assert_eq!(
                    dimensions,
                    if edge == 16 { (16, 8) } else { (width, height) }
                );
            }
        }
    }
    Ok(())
}

#[test]
fn resizes_uhd_jpeg_using_the_pixel_budget_and_preserves_grayscale() -> Result<()> {
    let (width, height) = (3840, 2160);
    let jpeg = fixture_jpeg(
        width,
        height,
        &[120, 200, 160].repeat(usize::from(width) * usize::from(height)),
        ColorType::Rgb,
        false,
    );
    let mut a = media(&jpeg);
    let mut b = media(&jpeg);
    for result in [&mut a, &mut b] {
        prepare(result, 191, 8 << 20, ImageResizeFallback::Error)?;
        let (output, _) = decode_jpeg(&result.bytes);
        assert_eq!(output.width, 191);
        assert!(
            (f64::from(output.height) - 191.0 * f64::from(height) / f64::from(width))
                .abs()
                <= 1.0
        );
    }
    assert_eq!(a.bytes, b.bytes);

    let gray = fixture_jpeg(33, 17, &[133; 33 * 17], ColorType::Luma, true);
    let mut gray = media(&gray);
    prepare(&mut gray, 16, LIMIT, ImageResizeFallback::Error)?;
    let (output, _) = decode_jpeg(&gray.bytes);
    assert_eq!(
        (output.width, output.height, output.pixel_format),
        (16, 8, PixelFormat::L8)
    );
    assert!(gray.bytes.windows(2).any(|marker| marker == b"\xff\xc0"));
    Ok(())
}

#[test]
fn composites_png_alpha_and_trns_over_white_for_jpeg() -> Result<()> {
    let rows = [&[0][..], &[20, 80, 140, 128].repeat(8)].concat().repeat(8);
    let rgba = png_with_rows(8, 8, PngColor::Rgba, &rows);
    let gray_alpha = png_with_rows(1, 32, PngColor::GrayAlpha, &[0, 37, 128].repeat(32));
    let key = png_with_chunks(
        (8, 8),
        PngColor::Gray,
        8,
        0,
        &[
            (b"tRNS", &[0, 37]),
            (
                b"IDAT",
                &zlib(&[0, 37, 37, 37, 37, 37, 37, 37, 37].repeat(8)),
            ),
        ],
    );
    for (bytes, expected) in [
        (&rgba, &[137, 167, 197][..]),
        (&gray_alpha, &[146]),
        (&key, &[255]),
    ] {
        let mut image = media(bytes);
        prepare_image(
            &mut image,
            16,
            LIMIT,
            ImageResizeFallback::Error,
            ImageOutputFormat::Jpeg,
            100,
        )?;
        let (decoded, pixels) = decode_jpeg(&image.bytes);
        assert_eq!(decoded.pixel_format.pixel_bytes(), expected.len());
        // Allow two levels for JPEG quantization and RGB round trips at quality 100.
        assert!(
            pixels.chunks_exact(expected.len()).all(|pixel| pixel
                .iter()
                .zip(expected)
                .all(|(&actual, &expected)| actual.abs_diff(expected) <= 2)),
            "{:?}",
            &pixels[..expected.len()]
        );
    }
    Ok(())
}

fn jpeg_marker(bytes: &[u8], code: u8) -> usize {
    bytes
        .windows(2)
        .position(|pair| pair == [0xff, code])
        .unwrap()
}

fn jpeg_segment_end(bytes: &[u8], marker: usize) -> usize {
    marker + 2 + usize::from(u16::from_be_bytes([bytes[marker + 2], bytes[marker + 3]]))
}

#[test]
fn rejects_truncation_at_multiple_offsets_and_codec_errors() {
    let pixels = (0_u8..=255).cycle().take(96 * 48).collect::<Vec<_>>();
    let jpeg = fixture_jpeg(96, 48, &pixels, ColorType::Luma, false);
    let scan_start = jpeg_segment_end(&jpeg, jpeg_marker(&jpeg, 0xda));
    let scan_end = jpeg.len() - 2;
    assert!(scan_end - scan_start > 4);
    for cut in [
        16,
        usize::midpoint(scan_start, scan_end),
        scan_end - 1,
        scan_end,
    ] {
        assert_exec_error(&jpeg[..cut], LIMIT, "JPEG");
    }

    let dqt = jpeg_marker(&jpeg, 0xdb);
    let mut missing_quantization = jpeg.clone();
    missing_quantization.drain(dqt..jpeg_segment_end(&jpeg, dqt));
    assert!(inspect(&missing_quantization, LIMIT).is_ok());
    assert_exec_error(
        &missing_quantization,
        LIMIT,
        "invalid or truncated JPEG image",
    );
}

#[test]
fn bounds_decode_when_jpeg_scan_data_ends_early() -> Result<()> {
    let image = fixture_jpeg(8, 24, &[128; 8 * 24], ColorType::Luma, false);
    let sof = jpeg_marker(&image, 0xc0);
    let scan_start = jpeg_segment_end(&image, jpeg_marker(&image, 0xda));
    assert!(scan_start + 1 < image.len() - 2);
    let mut too_tall = image.clone();
    too_tall[sof + 5..sof + 7].copy_from_slice(&48u16.to_be_bytes());
    let early_eoi = [&image[..=scan_start], b"\xff\xd9"].concat();

    const PIXEL_LIMIT: u64 = 1024;
    for (bytes, height) in [(&too_tall, 48), (&early_eoi, 24)] {
        let ImageDecision::Jpeg(source) = inspect(bytes, PIXEL_LIMIT)? else {
            panic!("expected a supported JPEG");
        };
        assert_eq!(
            (source.width, source.height, source.color),
            (8, height, PngColor::Gray)
        );
        match jpeg::decode(bytes, source, PIXEL_LIMIT) {
            Ok(Some(pixels)) => {
                assert_eq!(pixels.len(), 8 * height);
                assert!(pixels.len() as u64 <= PIXEL_LIMIT);
            }
            Err(DataFusionError::Execution(_)) => {}
            other => {
                panic!("expected a bounded grayscale decode or row error, got {other:?}")
            }
        }
    }
    Ok(())
}

#[test]
fn rejects_malformed_jpeg_and_applies_fallback_to_unsupported_frames() -> Result<()> {
    let sof = jpeg_marker(JPEG, 0xc0);
    let data_start = jpeg_segment_end(JPEG, jpeg_marker(JPEG, 0xda));
    assert_exec_error(&JPEG[..JPEG.len() - 2], LIMIT, "JPEG");
    let truncated = [&JPEG[..data_start], b"\xff\xd9"].concat();
    assert_exec_error(&truncated, LIMIT, "JPEG");
    let mut oversized = JPEG.to_vec();
    oversized[sof + 5..sof + 9].fill(0xff);
    assert_exec_error(&oversized, LIMIT, "image dimensions");
    let mut wrong_component_count = JPEG.to_vec();
    wrong_component_count[sof + 9] = 4;
    assert_exec_error(&wrong_component_count, LIMIT, "JPEG");

    for (marker, precision) in [(0xc1, 12), (0xc3, 8), (0xc9, 8)] {
        let mut unsupported = JPEG.to_vec();
        unsupported[sof + 1] = marker;
        unsupported[sof + 4] = precision;
        let mut image = media(&unsupported);
        let original = image.bytes.as_ptr();
        prepare_image(
            &mut image,
            16,
            LIMIT,
            ImageResizeFallback::Passthrough,
            ImageOutputFormat::Png,
            85,
        )?;
        assert_eq!(image.mime.as_deref(), Some("image/jpeg"));
        assert_eq!(image.bytes.as_ptr(), original);
        let error =
            prepare(&mut image, 16, LIMIT, ImageResizeFallback::Error).unwrap_err();
        assert!(error.to_string().contains("unsupported for JPEG"));
    }
    Ok(())
}

#[tokio::test]
async fn decode_panic_is_a_non_retryable_media_row_error() -> Result<()> {
    use std::sync::Arc;

    use arrow::array::{Array, AsArray, StringArray};
    use arrow::record_batch::RecordBatch;
    use async_trait::async_trait;
    use datafusion_execution::{TaskContext, config::SessionConfig};
    use datafusion_physical_expr::expressions::Column;
    use datafusion_physical_plan::{ExecutionPlan, test::TestMemoryExec};
    use futures::TryStreamExt;

    use crate::llm::{LlmExec, LlmProviderRegistry, MediaPlan, MockLlmBackend, TaskKind};
    use crate::{MediaRef, MediaResolver};

    #[derive(Debug)]
    struct Resolver;

    #[async_trait]
    impl MediaResolver for Resolver {
        async fn resolve(
            &self,
            reference: &MediaRef,
            _: Option<u64>,
        ) -> Result<ResolvedMedia> {
            let mut image = media(JPEG);
            if reference.uri.ends_with("/panic") {
                image = media(&[JPEG, PANIC_SUFFIX].concat());
            }
            Ok(image)
        }
    }

    let batch = RecordBatch::try_from_iter([
        (
            "prompt",
            Arc::new(StringArray::from(vec!["before", "panic", "after"]))
                as arrow::array::ArrayRef,
        ),
        (
            "media",
            Arc::new(StringArray::from(vec![
                "memory://test/before",
                "memory://test/panic",
                "memory://test/after",
            ])),
        ),
    ])?;
    let schema = batch.schema();
    let input = TestMemoryExec::try_new_exec(&[vec![batch]], schema, None)?;
    let registry = LlmProviderRegistry::default();
    registry.register("mock", Arc::new(MockLlmBackend))?;
    let task = Arc::new(
        TaskContext::default().with_session_config(
            SessionConfig::new()
                .with_extension(Arc::new(registry))
                .with_extension(Arc::new(Arc::new(Resolver) as Arc<dyn MediaResolver>)),
        ),
    );
    let exec = LlmExec::try_new_task_from_task_context(
        input,
        Arc::new(Column::new("prompt", 0)),
        Some(MediaPlan::new(Arc::new(Column::new("media", 1)))),
        TaskKind::Vision,
        "test".into(),
        r#"{"provider":"mock","inflight_limit":1,"on_error":"envelope","image_max_edge":16}"#,
        "answer".into(),
        &task,
    )?;
    let batches = exec.execute(0, task)?.try_collect::<Vec<_>>().await?;
    let actual: Vec<_> = batches
        .iter()
        .flat_map(|batch| {
            let envelope = batch.column(2).as_struct();
            let answers = envelope.column(0).as_string::<i32>();
            let codes = envelope.column(1).as_string::<i32>();
            let messages = envelope.column(2).as_string::<i32>();
            let retryable = envelope.column(3).as_boolean();
            (0..batch.num_rows()).map(move |row| {
                (
                    answers.is_valid(row).then(|| answers.value(row)),
                    codes.is_valid(row).then(|| codes.value(row)),
                    messages.is_valid(row).then(|| messages.value(row)),
                    retryable.is_valid(row).then(|| retryable.value(row)),
                )
            })
        })
        .collect();
    assert_eq!(
        actual,
        [
            (Some("mock[test]: before"), None, None, None),
            (
                None,
                Some("PERMANENT_HTTP"),
                Some("media: Execution error: image processing task failed"),
                Some(false)
            ),
            (Some("mock[test]: after"), None, None, None),
        ]
    );
    Ok(())
}
