// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::ops::Range;
use std::sync::Arc;

use datafusion_common::{Result, ScalarValue, exec_datafusion_err, exec_err, plan_err};
use serde::Deserialize;
use serde_json::Value;

use super::ImageOutputFormat;
use super::image::{
    JPEG_MIME, MAX_PIXELS, PNG_MIME, TransformImage, checked_pixels, detect_mime,
    encode_rgb,
};
use super::transform::{
    MediaTransformOp, OpOptions, ScalarArgument, deserialize_options,
};
use crate::ResolvedMedia;

const DECODED_LIMIT: u64 = 32 << 20;

#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum CoordMode {
    #[default]
    Pixel,
    Normalized,
}

#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(super) struct ImageCrop {
    coord_mode: CoordMode,
    clamp: bool,
    max_edge: u32,
    output_format: ImageOutputFormat,
    jpeg_quality: u8,
}

impl Default for ImageCrop {
    fn default() -> Self {
        Self {
            coord_mode: CoordMode::Pixel,
            clamp: true,
            max_edge: u32::MAX,
            output_format: ImageOutputFormat::Preserve,
            jpeg_quality: 85,
        }
    }
}

impl MediaTransformOp for ImageCrop {
    fn name(&self) -> &'static str {
        "image_crop"
    }

    fn scalar_arguments(&self) -> &'static [ScalarArgument] {
        &[ScalarArgument::Number; 4]
    }

    fn configure(&self, options: Value) -> Result<Arc<dyn MediaTransformOp>> {
        let op: Self = deserialize_options(self.name(), options)?;
        validate_encoding(self.name(), "max_edge", op.max_edge, op.jpeg_quality)?;
        Ok(Arc::new(op))
    }

    fn output_mime(&self, inputs: &[ResolvedMedia]) -> &'static str {
        output_mime(inputs, self.output_format)
    }

    fn apply(
        &self,
        inputs: Vec<ResolvedMedia>,
        options: &OpOptions,
    ) -> Result<ResolvedMedia> {
        let [x, y, w, h] = options.arguments.as_slice() else {
            return exec_err!("image_crop requires four coordinate values");
        };
        let input = first(&inputs)?;
        let image = TransformImage::read(&input.bytes, DECODED_LIMIT)?;
        let (width, height) = image.dimensions();
        let region = (self.bounds(x, w, width)?, self.bounds(y, h, height)?);
        let mime = self.output_mime(&inputs);
        let bytes = image.encode(
            Some(region),
            self.max_edge as usize,
            mime == JPEG_MIME,
            self.jpeg_quality,
            &options.cancel,
        )?;
        Ok(output(bytes, mime))
    }
}

impl ImageCrop {
    fn bounds(
        &self,
        start: &ScalarValue,
        extent: &ScalarValue,
        size: usize,
    ) -> Result<Range<usize>> {
        let (start, end) = match self.coord_mode {
            CoordMode::Pixel => {
                let (ScalarValue::Int64(Some(start)), ScalarValue::Int64(Some(extent))) =
                    (start, extent)
                else {
                    return exec_err!("pixel crop coordinates must be integers");
                };
                if *extent <= 0 {
                    return exec_err!("crop width and height must be positive");
                }
                let start = i128::from(*start);
                (start, start + i128::from(*extent))
            }
            CoordMode::Normalized => {
                let start = normalized(start)?;
                let extent = normalized(extent)?;
                if extent == 0.0 {
                    return exec_err!("crop width and height must be positive");
                }
                // Floor the origin and ceil the far edge to cover the requested region.
                let far = start + extent;
                let scale = size as f64;
                let left = (start * scale).floor() as i128;
                let right = (far * scale).ceil() as i128;
                (left, right.max(left + 1))
            }
        };
        let size = size as i128;
        if !self.clamp && (start < 0 || end > size) {
            return exec_err!("crop rectangle is outside the image");
        }
        let start = start.clamp(0, size);
        let end = end.clamp(0, size);
        if start >= end {
            return exec_err!("crop rectangle does not intersect the image");
        }
        Ok(start as usize..end as usize)
    }
}

fn normalized(value: &ScalarValue) -> Result<f64> {
    let value = match value {
        ScalarValue::Float64(Some(value)) => *value,
        ScalarValue::Int64(Some(value)) => *value as f64,
        _ => return exec_err!("normalized crop coordinates must be numbers"),
    };
    if !(0.0..=1.0).contains(&value) {
        return exec_err!("normalized crop coordinates must be between 0 and 1");
    }
    Ok(value)
}

#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(super) struct ImageGrid {
    cell_max_edge: u32,
    gap_px: u32,
    padding_rgb: [u8; 3],
    output_format: ImageOutputFormat,
    jpeg_quality: u8,
}

impl Default for ImageGrid {
    fn default() -> Self {
        Self {
            cell_max_edge: 384,
            gap_px: 0,
            padding_rgb: [0; 3],
            output_format: ImageOutputFormat::Jpeg,
            jpeg_quality: 85,
        }
    }
}

impl MediaTransformOp for ImageGrid {
    fn name(&self) -> &'static str {
        "image_grid"
    }

    fn accepts_list(&self) -> bool {
        true
    }

    fn scalar_arguments(&self) -> &'static [ScalarArgument] {
        &[ScalarArgument::Integer]
    }

    fn configure(&self, options: Value) -> Result<Arc<dyn MediaTransformOp>> {
        let op: Self = deserialize_options(self.name(), options)?;
        validate_encoding(
            self.name(),
            "cell_max_edge",
            op.cell_max_edge,
            op.jpeg_quality,
        )?;
        Ok(Arc::new(op))
    }

    fn output_mime(&self, inputs: &[ResolvedMedia]) -> &'static str {
        output_mime(inputs, self.output_format)
    }

    fn apply(
        &self,
        inputs: Vec<ResolvedMedia>,
        options: &OpOptions,
    ) -> Result<ResolvedMedia> {
        let [ScalarValue::Int64(Some(cols))] = options.arguments.as_slice() else {
            return exec_err!("image_grid requires an integer cols");
        };
        let cols = u32::try_from(*cols)
            .ok()
            .filter(|cols| *cols > 0)
            .ok_or_else(|| {
                exec_datafusion_err!("image_grid cols must be a positive u32")
            })?;
        let rows = (options.media_slots as u32).div_ceil(cols);
        let width = self.canvas_edge(cols)?;
        let height = self.canvas_edge(rows)?;
        let pixels = checked_pixels(width, height, MAX_PIXELS)? as usize;
        let mime = self.output_mime(&inputs);
        if mime == JPEG_MIME && width.max(height) > u32::from(u16::MAX) {
            return exec_err!("image_grid canvas dimensions exceed the JPEG limit");
        }

        let mut canvas = vec![0; pixels * 3];
        if self.padding_rgb != [0; 3] {
            for pixel in canvas.as_chunks_mut::<3>().0 {
                *pixel = self.padding_rgb;
            }
        }
        let stride = width as usize * 3;
        let edge = self.cell_max_edge as usize;
        let gap = self.gap_px as usize;
        let offset = |cell| cell * edge + cell * gap;
        for (input, &index) in inputs.iter().zip(&options.media_positions) {
            options.check_cancelled()?;
            let left = offset(index % cols as usize);
            let top = offset(index / cols as usize);
            let image = TransformImage::read(&input.bytes, DECODED_LIMIT)?;
            image.fit_rgb(
                edge,
                self.padding_rgb,
                &options.cancel,
                |x, y, row_width, rgb| {
                    let start = (top + y) * stride + (left + x) * 3;
                    canvas[start..start + row_width * 3].copy_from_slice(rgb);
                },
            )?;
        }
        options.check_cancelled()?;
        let bytes =
            encode_rgb(width, height, &canvas, mime == JPEG_MIME, self.jpeg_quality)?;
        Ok(output(bytes, mime))
    }
}

impl ImageGrid {
    fn canvas_edge(&self, cells: u32) -> Result<u32> {
        let edge = u64::from(cells) * u64::from(self.cell_max_edge);
        let gaps = u64::from(cells.saturating_sub(1)) * u64::from(self.gap_px);
        edge.checked_add(gaps)
            .and_then(|size| u32::try_from(size).ok())
            .ok_or_else(|| exec_datafusion_err!("image_grid canvas dimensions overflow"))
    }
}

#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(super) struct ImageTranscode {
    max_edge: u32,
    output_format: ImageOutputFormat,
    jpeg_quality: u8,
}

impl Default for ImageTranscode {
    fn default() -> Self {
        Self {
            max_edge: u32::MAX,
            output_format: ImageOutputFormat::Preserve,
            jpeg_quality: 85,
        }
    }
}

impl MediaTransformOp for ImageTranscode {
    fn name(&self) -> &'static str {
        "image_transcode"
    }

    fn configure(&self, options: Value) -> Result<Arc<dyn MediaTransformOp>> {
        let op: Self = deserialize_options(self.name(), options)?;
        validate_encoding(self.name(), "max_edge", op.max_edge, op.jpeg_quality)?;
        Ok(Arc::new(op))
    }

    fn output_mime(&self, inputs: &[ResolvedMedia]) -> &'static str {
        output_mime(inputs, self.output_format)
    }

    fn apply(
        &self,
        inputs: Vec<ResolvedMedia>,
        options: &OpOptions,
    ) -> Result<ResolvedMedia> {
        let input = first(&inputs)?;
        let image = TransformImage::read(&input.bytes, DECODED_LIMIT)?;
        let (width, height) = image.dimensions();
        let max_edge = self.max_edge as usize;
        let mime = self.output_mime(&inputs);
        if self.output_format == ImageOutputFormat::Preserve
            && width.max(height) <= max_edge
        {
            image.validate(&options.cancel)?;
            return Ok(ResolvedMedia {
                bytes: input.bytes.clone(),
                mime: Some(mime.into()),
                etag: None,
            });
        }
        let bytes = image.encode(
            None,
            max_edge,
            mime == JPEG_MIME,
            self.jpeg_quality,
            &options.cancel,
        )?;
        Ok(output(bytes, mime))
    }
}

fn validate_encoding(name: &str, edge_name: &str, edge: u32, quality: u8) -> Result<()> {
    if edge == 0 {
        return plan_err!("{name}() {edge_name} must be positive");
    }
    if !(1..=100).contains(&quality) {
        return plan_err!("{name}() jpeg_quality must be between 1 and 100");
    }
    Ok(())
}

fn first(inputs: &[ResolvedMedia]) -> Result<&ResolvedMedia> {
    inputs
        .first()
        .ok_or_else(|| exec_datafusion_err!("image input is missing"))
}

fn output_mime(inputs: &[ResolvedMedia], format: ImageOutputFormat) -> &'static str {
    match format {
        ImageOutputFormat::Jpeg => JPEG_MIME,
        ImageOutputFormat::Png => PNG_MIME,
        ImageOutputFormat::Preserve => {
            if inputs.first().and_then(|input| detect_mime(&input.bytes))
                == Some(JPEG_MIME)
            {
                JPEG_MIME
            } else {
                PNG_MIME
            }
        }
    }
}

fn output(bytes: Vec<u8>, mime: &'static str) -> ResolvedMedia {
    ResolvedMedia {
        bytes: bytes.into(),
        mime: Some(mime.into()),
        etag: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(
        arguments: Vec<ScalarValue>,
        slots: usize,
        positions: Vec<usize>,
    ) -> OpOptions {
        OpOptions::for_test(arguments, slots, positions)
    }

    fn png(width: u32, height: u32, pixels: &[u8]) -> ResolvedMedia {
        output(
            encode_rgb(width, height, pixels, false, 85).unwrap(),
            PNG_MIME,
        )
    }

    fn read(media: &ResolvedMedia) -> ((usize, usize), Vec<u8>) {
        let image = TransformImage::read(&media.bytes, DECODED_LIMIT).unwrap();
        let (width, height) = image.dimensions();
        let mut pixels = Vec::new();
        image
            .fit_rgb(
                width.max(height),
                [0; 3],
                &super::super::CancellationToken::new(),
                |_, _, _, row| pixels.extend_from_slice(row),
            )
            .unwrap();
        ((width, height), pixels)
    }

    #[test]
    fn crop_pixel_normalized_clamp_and_scaled_output() {
        let pixels = (0..8 * 4 * 3).collect::<Vec<u8>>();
        let input = png(8, 4, &pixels);
        let pixel = ImageCrop::default();
        let run = |crop: &ImageCrop, args: [i64; 4]| {
            crop.apply(
                vec![input.clone()],
                &options(
                    args.into_iter().map(ScalarValue::from).collect(),
                    1,
                    vec![0],
                ),
            )
        };
        let actual = run(&pixel, [2, 1, 3, 2]).unwrap();
        let expected = [&pixels[30..39], &pixels[54..63]].concat();
        assert_eq!(read(&actual), ((3, 2), expected));
        assert_eq!(read(&run(&pixel, [-2, 0, 3, 5]).unwrap()).0, (1, 4));
        assert_eq!(
            read(&run(&pixel, [7, 3, i64::MAX, i64::MAX]).unwrap()).0,
            (1, 1)
        );
        for args in [[0, 0, 0, 1], [0, 0, 1, -1], [8, 0, 1, 1], [0, 4, 1, 1]] {
            assert!(run(&pixel, args).is_err(), "{args:?}");
        }
        let strict = ImageCrop {
            clamp: false,
            ..ImageCrop::default()
        };
        for args in [[-1, 0, 3, 1], [5, 0, 4, 1], [0, 2, 1, 3]] {
            assert!(run(&strict, args).is_err(), "{args:?}");
        }

        let normalized = ImageCrop {
            coord_mode: CoordMode::Normalized,
            ..ImageCrop::default()
        };
        let run_norm = |crop: &ImageCrop, args: [f64; 4]| {
            crop.apply(
                vec![input.clone()],
                &options(
                    args.into_iter().map(ScalarValue::from).collect(),
                    1,
                    vec![0],
                ),
            )
        };
        assert_eq!(
            read(&run_norm(&normalized, [0.25, 0.25, 0.375, 0.5]).unwrap()),
            read(&actual)
        );
        assert_eq!(
            read(&run_norm(&normalized, [0.75, 0.5, 0.5, 0.75]).unwrap()).0,
            (2, 2)
        );
        assert!(
            run_norm(
                &ImageCrop {
                    clamp: false,
                    ..normalized
                },
                [0.75, 0.5, 0.5, 0.75]
            )
            .is_err()
        );
        for x in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
            assert!(run_norm(&normalized, [x, 0.0, 1.0, 1.0]).is_err());
        }

        let scaled = |quality| ImageCrop {
            max_edge: 4,
            output_format: ImageOutputFormat::Jpeg,
            jpeg_quality: quality,
            ..ImageCrop::default()
        };
        let low = run(&scaled(10), [0, 0, 8, 4]).unwrap();
        let high = run(&scaled(100), [0, 0, 8, 4]).unwrap();
        assert_eq!(detect_mime(&low.bytes), Some(JPEG_MIME));
        assert_eq!(read(&low).0, (4, 2));
        assert_ne!(low.bytes, high.bytes);
    }

    #[test]
    fn grid_dimensions_centered_padding_gaps_and_missing_slots() {
        let red = [255, 0, 0];
        let blue = [0, 0, 255];
        let pad = [13, 21, 34];
        let horizontal = png(8, 4, &red.repeat(32));
        let vertical = png(2, 4, &blue.repeat(8));
        let op = ImageGrid {
            cell_max_edge: 4,
            gap_px: 1,
            padding_rgb: pad,
            output_format: ImageOutputFormat::Png,
            ..ImageGrid::default()
        };
        let grid = op
            .apply(
                vec![horizontal.clone(), vertical.clone(), horizontal.clone()],
                &options(vec![2i64.into()], 4, vec![0, 1, 3]),
            )
            .unwrap();
        let (size, pixels) = read(&grid);
        assert_eq!(size, (9, 9));
        let at = |x: usize, y: usize| &pixels[(y * 9 + x) * 3..][..3];
        for (x, y, expected) in [
            (0, 0, pad),
            (0, 1, red),
            (3, 2, red),
            (0, 3, pad),
            (4, 1, pad),
            (5, 1, pad),
            (6, 0, blue),
            (7, 3, blue),
            (8, 3, pad),
            (6, 4, pad),
            (0, 6, pad),
            (5, 6, red),
            (8, 7, red),
            (8, 8, pad),
        ] {
            assert_eq!(at(x, y), expected, "{x},{y}");
        }
        let grid = op
            .apply(
                vec![vertical.clone(); 6],
                &options(vec![3i64.into()], 6, (0..6).collect()),
            )
            .unwrap();
        assert_eq!(read(&grid).0, (14, 9));
        let oversized = ImageGrid {
            cell_max_edge: 8192,
            ..op
        };
        let error = oversized
            .apply(vec![vertical], &options(vec![2i64.into()], 1, vec![0]))
            .unwrap_err();
        assert!(error.to_string().contains("67108864 pixels"));
    }

    #[test]
    fn transcode_formats_bounds_and_determinism() {
        let colors = [61, 83, 127];
        let input = png(96, 48, &colors.repeat(96 * 48));
        let args = options(vec![], 1, vec![0]);
        let to_jpeg = ImageTranscode {
            max_edge: 32,
            output_format: ImageOutputFormat::Jpeg,
            ..ImageTranscode::default()
        };
        let jpeg = to_jpeg.apply(vec![input.clone()], &args).unwrap();
        assert_eq!(jpeg, to_jpeg.apply(vec![input.clone()], &args).unwrap());
        assert_eq!(detect_mime(&jpeg.bytes), Some(JPEG_MIME));
        assert_eq!(read(&jpeg).0, (32, 16));
        let to_png = ImageTranscode {
            max_edge: 16,
            output_format: ImageOutputFormat::Png,
            ..ImageTranscode::default()
        };
        let converted = to_png.apply(vec![jpeg.clone()], &args).unwrap();
        assert_eq!(converted, to_png.apply(vec![jpeg.clone()], &args).unwrap());
        assert_eq!(detect_mime(&converted.bytes), Some(PNG_MIME));
        assert_eq!(read(&converted).0, (16, 8));
        assert_eq!(
            ImageTranscode::default()
                .apply(vec![input.clone()], &args)
                .unwrap(),
            input
        );
        assert_eq!(
            ImageTranscode::default()
                .apply(vec![jpeg.clone()], &args)
                .unwrap(),
            jpeg
        );
    }

    #[test]
    fn malformed_and_oversized_images_return_errors() {
        let invalid = output(b"not an image".to_vec(), PNG_MIME);
        // The PNG encoder writes valid chunk CRCs and a tiny compressed stream,
        // claiming a pixel count many orders of magnitude larger than the cap.
        let huge = png(u32::MAX, u32::MAX, &[1, 2, 3]);
        let mut huge_jpeg = include_bytes!("../../tests/fixtures/vision.jpeg").to_vec();
        let frame = huge_jpeg
            .windows(2)
            .position(|marker| marker == b"\xff\xc0")
            .unwrap();
        huge_jpeg[frame + 5..frame + 9].fill(0xff);
        // Valid headers within the pixel cap still need to validate the entire
        // compressed stream, including the part below a crop.
        let truncated = png(1, 4, &[1, 2, 3, 4, 5, 6]);
        let transcode = ImageTranscode::default();
        for input in [huge, output(huge_jpeg, JPEG_MIME)] {
            let error = transcode
                .apply(vec![input], &options(vec![], 1, vec![0]))
                .unwrap_err();
            assert!(error.to_string().contains("image dimensions must declare"));
        }
        for input in [invalid, truncated.clone()] {
            assert!(
                transcode
                    .apply(vec![input], &options(vec![], 1, vec![0]))
                    .is_err()
            );
        }
        let crop = ImageCrop::default();
        let one = options(
            [0i64, 0, 1, 1].into_iter().map(ScalarValue::from).collect(),
            1,
            vec![0],
        );
        assert!(crop.apply(vec![truncated], &one).is_err());
    }
}
