// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::borrow::Cow;
use std::io::{Read, Take, Write};
use std::ops::Range;

use datafusion_common::{Result, exec_datafusion_err, exec_err};
use datafusion_common_runtime::SpawnedTask;
use flate2::{Compression, bufread::ZlibDecoder, write::ZlibEncoder};

use super::CancellationToken;
use super::options::{ImageOutputFormat, ImageResizeFallback, LlmOptions};
use super::transform::check_cancelled;
use crate::ResolvedMedia;

mod jpeg;

const PNG_SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
pub(super) const PNG_MIME: &str = "image/png";
pub(super) const JPEG_MIME: &str = jpeg::MIME;
pub(super) const MAX_PIXELS: u64 = 64 << 20;

pub(super) fn detect_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(PNG_SIGNATURE) {
        Some(PNG_MIME)
    } else if bytes.starts_with(b"\xff\xd8") {
        Some(JPEG_MIME)
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some("image/gif")
    } else if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
        Some("image/webp")
    } else if bytes.get(4..8) == Some(b"ftyp") && bytes.len() >= 16 {
        match bytes.get(8..12) {
            Some(b"avif" | b"avis") => Some("image/avif"),
            Some(b"heic" | b"heix" | b"mif1" | b"msf1") => Some("image/heif"),
            Some(b"M4A " | b"M4B ") => Some("audio/mp4"),
            Some(b"qt  ") => Some("video/quicktime"),
            _ => Some("video/mp4"),
        }
    } else {
        None
    }
}

#[derive(Debug)]
enum ImageDecision<'a> {
    Png(Png<'a>),
    Jpeg(Raster),
    Passthrough {
        mime: &'static str,
        format: &'static str,
    },
}

pub(super) async fn prepare(
    mut media: ResolvedMedia,
    max_edge: u32,
    options: &LlmOptions,
) -> Result<ResolvedMedia> {
    let max_media_bytes = options.media_byte_limit();
    let fallback = options.image_resize_fallback;
    let output = options.image_output_format;
    let quality = options.image_jpeg_quality();
    SpawnedTask::spawn_blocking(move || {
        prepare_image(
            &mut media,
            max_edge,
            max_media_bytes,
            fallback,
            output,
            quality,
        )?;
        Ok(media)
    })
    .await
    .map_err(|_| exec_datafusion_err!("image processing task failed"))?
}

fn prepare_image(
    media: &mut ResolvedMedia,
    max_edge: u32,
    max_media_bytes: u64,
    fallback: ImageResizeFallback,
    output: ImageOutputFormat,
    quality: u8,
) -> Result<()> {
    let max_edge = max_edge as usize;
    let (mime, encoded) = match inspect(&media.bytes, max_media_bytes)? {
        ImageDecision::Png(png) => {
            let target = png.raster.downsample(max_edge);
            let mut rows = png.rows();
            if output != ImageOutputFormat::Jpeg && target == png.raster {
                for _ in 0..png.raster.height {
                    rows.read(false)?;
                }
                rows.finish()?;
                (PNG_MIME, None)
            } else {
                transcode(
                    png.raster,
                    target,
                    Scanlines::Png(rows),
                    png.transparency,
                    output == ImageOutputFormat::Jpeg,
                    quality,
                )?
            }
        }
        ImageDecision::Jpeg(source) => {
            let Some(pixels) = jpeg::decode(&media.bytes, source, max_media_bytes)?
            else {
                return passthrough(media, jpeg::MIME, "JPEG", fallback);
            };
            let target = source.downsample(max_edge);
            if output != ImageOutputFormat::Png && target == source {
                (jpeg::MIME, None)
            } else {
                let rows = Scanlines::Decoded(
                    pixels.chunks_exact(source.width * source.color.channels()),
                );
                transcode(
                    source,
                    target,
                    rows,
                    None,
                    output != ImageOutputFormat::Png,
                    quality,
                )?
            }
        }
        ImageDecision::Passthrough { mime, format } => {
            return passthrough(media, mime, format, fallback);
        }
    };
    if let Some(bytes) = encoded {
        media.bytes = bytes.into();
    }
    media.mime = Some(mime.into());
    Ok(())
}

fn passthrough(
    media: &mut ResolvedMedia,
    mime: &str,
    format: &str,
    fallback: ImageResizeFallback,
) -> Result<()> {
    if fallback == ImageResizeFallback::Error {
        return exec_err!("image resize is unsupported for {format}");
    }
    media.mime.get_or_insert_with(|| mime.into());
    Ok(())
}

fn inspect(bytes: &[u8], max_media_bytes: u64) -> Result<ImageDecision<'_>> {
    if bytes.len() < 8 {
        return exec_err!("image header is truncated");
    }
    if let Some(chunks) = bytes.strip_prefix(PNG_SIGNATURE) {
        let png = Png::parse(chunks, max_media_bytes)?;
        return Ok(if png.interlaced {
            ImageDecision::Passthrough {
                mime: PNG_MIME,
                format: "interlaced PNG",
            }
        } else {
            ImageDecision::Png(png)
        });
    }
    if bytes.starts_with(b"\xff\xd8") {
        let header = jpeg::jpeg_dimensions(bytes)
            .ok_or_else(|| exec_datafusion_err!("invalid JPEG header or markers"))?;
        checked_pixels(header.width, header.height, max_media_bytes)?;
        return Ok(if let Some(color) = header.color {
            ImageDecision::Jpeg(Raster {
                width: header.width as usize,
                height: header.height as usize,
                color,
            })
        } else {
            ImageDecision::Passthrough {
                mime: jpeg::MIME,
                format: "JPEG",
            }
        });
    }
    let (format, mime, dimensions) =
        if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
            ("GIF", "image/gif", gif_dimensions(bytes))
        } else if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
            ("WebP", "image/webp", webp_dimensions(bytes))
        } else {
            return exec_err!("unknown image format");
        };
    let (width, height) =
        dimensions.ok_or_else(|| exec_datafusion_err!("invalid {format} header"))?;
    checked_pixels(width, height, max_media_bytes)?;
    Ok(ImageDecision::Passthrough { mime, format })
}

pub(super) fn checked_pixels(
    width: u32,
    height: u32,
    max_media_bytes: u64,
) -> Result<u64> {
    let limit = MAX_PIXELS.min(max_media_bytes);
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| exec_datafusion_err!("image pixel count overflow"))?;
    if pixels == 0 || pixels > limit {
        return exec_err!("image dimensions must declare between 1 and {limit} pixels");
    }
    Ok(pixels)
}

fn gif_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    let &[w1, w2, h1, h2, flags, _, _] = bytes.get(6..13)? else {
        return None;
    };
    let color_table_size = if flags & 0x80 != 0 {
        3 << ((flags & 7) + 1)
    } else {
        0
    };
    (bytes.len() > 13 + color_table_size && bytes.last() == Some(&0x3b)).then_some((
        u32::from(u16::from_le_bytes([w1, w2])),
        u32::from(u16::from_le_bytes([h1, h2])),
    ))
}

fn webp_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    let file_size =
        usize::try_from(u32::from_le_bytes(*bytes.get(4..)?.first_chunk::<4>()?)).ok()?;
    if !file_size.is_multiple_of(2) {
        return None;
    }
    let (name, contents) = bytes
        .get(12..file_size.checked_add(8)?)?
        .split_first_chunk::<4>()?;
    let (length, contents) = contents.split_first_chunk::<4>()?;
    let length = usize::try_from(u32::from_le_bytes(*length)).ok()?;
    let (contents, rest) = contents.split_at_checked(length)?;
    if !length.is_multiple_of(2) && rest.first() != Some(&0) {
        return None;
    }
    match (name, contents) {
        (b"VP8 ", [tag, _, _, 0x9d, 0x01, 0x2a, w1, w2, h1, h2, ..]) if tag & 1 == 0 => {
            Some((
                u32::from(u16::from_le_bytes([*w1, *w2]) & 0x3fff),
                u32::from(u16::from_le_bytes([*h1, *h2]) & 0x3fff),
            ))
        }
        (b"VP8L", [0x2f, b1, b2, b3, b4, ..]) => {
            let packed = u32::from_le_bytes([*b1, *b2, *b3, *b4]);
            (packed >> 29 == 0)
                .then_some(((packed & 0x3fff) + 1, ((packed >> 14) & 0x3fff) + 1))
        }
        (b"VP8X", [_, _, _, _, w1, w2, w3, h1, h2, h3]) => Some((
            u32::from_le_bytes([*w1, *w2, *w3, 0]) + 1,
            u32::from_le_bytes([*h1, *h2, *h3, 0]) + 1,
        )),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PngColor {
    Gray = 0,
    Rgb = 2,
    GrayAlpha = 4,
    Rgba = 6,
}

impl PngColor {
    fn color_channels(self) -> usize {
        match self {
            Self::Gray | Self::GrayAlpha => 1,
            Self::Rgb | Self::Rgba => 3,
        }
    }

    fn has_alpha(self) -> bool {
        matches!(self, Self::GrayAlpha | Self::Rgba)
    }

    fn channels(self) -> usize {
        self.color_channels() + usize::from(self.has_alpha())
    }

    fn with_alpha(self) -> Self {
        match self {
            Self::Gray | Self::GrayAlpha => Self::GrayAlpha,
            Self::Rgb | Self::Rgba => Self::Rgba,
        }
    }
}

#[derive(Debug)]
struct Png<'a> {
    raster: Raster,
    interlaced: bool,
    inflated_len: u64,
    transparency: Option<[u8; 3]>,
    idat: Cow<'a, [u8]>,
}

impl<'a> Png<'a> {
    fn parse(bytes: &'a [u8], max_media_bytes: u64) -> Result<Self> {
        let Some((b"IHDR", header, mut chunks)) = png_chunk(bytes) else {
            return exec_err!("invalid PNG IHDR chunk or CRC");
        };
        let Some((
            &[w1, w2, w3, w4, h1, h2, h3, h4],
            &[depth, color, compression, filter, interlace],
        )) = header.split_first_chunk::<8>()
        else {
            return exec_err!("invalid PNG IHDR length");
        };
        let width = u32::from_be_bytes([w1, w2, w3, w4]);
        let height = u32::from_be_bytes([h1, h2, h3, h4]);
        let pixels = checked_pixels(width, height, max_media_bytes)?;
        if depth != 8 {
            return exec_err!("PNG bit depth must be 8");
        }
        let color = match color {
            0 => PngColor::Gray,
            2 => PngColor::Rgb,
            4 => PngColor::GrayAlpha,
            6 => PngColor::Rgba,
            _ => return exec_err!("unsupported PNG color type"),
        };
        if compression != 0 || filter != 0 || interlace > 1 {
            return exec_err!("invalid PNG compression, filter, or interlace method");
        }
        let pixel_bytes = pixels
            .checked_mul(color.channels() as u64)
            .ok_or_else(|| exec_datafusion_err!("PNG decoded size overflow"))?;
        if pixel_bytes > max_media_bytes {
            return exec_err!(
                "PNG decoded pixels exceed max_media_bytes {max_media_bytes}"
            );
        }
        // One filter byte precedes each non-interlaced scanline.
        let inflated_len = pixel_bytes + u64::from(height);
        let mut idat = Cow::Borrowed(&[][..]);
        let mut seen_idat = false;
        let mut ended_idat = false;
        let mut seen_palette = false;
        let mut transparency = None;
        loop {
            let Some((kind, data, rest)) = png_chunk(chunks) else {
                return exec_err!("invalid PNG chunk length or CRC");
            };
            chunks = rest;
            match kind {
                b"IDAT" if !ended_idat => {
                    seen_idat = true;
                    if idat.is_empty() {
                        idat = Cow::Borrowed(data);
                    } else {
                        idat.to_mut().extend_from_slice(data);
                    }
                }
                b"IEND" if data.is_empty() && rest.is_empty() && idat.len() >= 8 => {
                    return Ok(Self {
                        raster: Raster {
                            width: width as usize,
                            height: height as usize,
                            color,
                        },
                        interlaced: interlace == 1,
                        inflated_len,
                        transparency,
                        idat,
                    });
                }
                b"PLTE"
                    if !seen_palette
                        && !seen_idat
                        && transparency.is_none()
                        && color.color_channels() == 3
                        && (3..=768).contains(&data.len())
                        && data.len().is_multiple_of(3) =>
                {
                    seen_palette = true;
                }
                b"tRNS" if !seen_idat && transparency.is_none() && !color.has_alpha() => {
                    transparency = Some(match (color, data) {
                        (PngColor::Gray, &[0, gray]) => [gray, 0, 0],
                        (PngColor::Rgb, &[0, red, 0, green, 0, blue]) => {
                            [red, green, blue]
                        }
                        _ => return exec_err!("invalid PNG transparency chunk"),
                    });
                }
                b"tRNS" => return exec_err!("invalid PNG transparency chunk order"),
                _ if kind[0].is_ascii_lowercase()
                    && kind.iter().all(u8::is_ascii_alphabetic) =>
                {
                    ended_idat = seen_idat;
                }
                _ => return exec_err!("invalid or unsupported PNG chunk"),
            }
        }
    }

    fn rows(&self) -> PngRows<'_> {
        let channels = self.raster.color.channels();
        let stride = self.raster.width * channels + 1;
        PngRows {
            decoder: ZlibDecoder::new(self.idat.as_ref()).take(self.inflated_len),
            current: vec![0; stride],
            previous: vec![0; stride],
            channels,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Raster {
    width: usize,
    height: usize,
    color: PngColor,
}

impl Raster {
    fn downsample(self, max_edge: usize) -> Self {
        let long_edge = self.width.max(self.height) as u64;
        if long_edge <= max_edge as u64 {
            return self;
        }
        let scale = |edge: usize| {
            ((edge as u64 * max_edge as u64 + long_edge / 2) / long_edge).max(1) as usize
        };
        Self {
            width: scale(self.width),
            height: scale(self.height),
            color: self.color,
        }
    }
}

enum Scanlines<'a> {
    Png(PngRows<'a>),
    Decoded(std::slice::ChunksExact<'a, u8>),
    Region {
        rows: Box<Self>,
        columns: Range<usize>,
        trailing: usize,
        cancel: &'a CancellationToken,
    },
}

impl Scanlines<'_> {
    fn read(&mut self) -> Result<&[u8]> {
        match self {
            Self::Png(rows) => rows.read(true),
            Self::Decoded(rows) => rows
                .next()
                .ok_or_else(|| exec_datafusion_err!("invalid JPEG scanline count")),
            Self::Region {
                rows,
                columns,
                cancel,
                ..
            } => {
                check_cancelled(cancel)?;
                Ok(&rows.read()?[columns.clone()])
            }
        }
    }

    fn finish(self) -> Result<()> {
        match self {
            Self::Png(rows) => rows.finish(),
            Self::Decoded(_) => Ok(()),
            Self::Region {
                mut rows,
                trailing,
                cancel,
                ..
            } => {
                for _ in 0..trailing {
                    check_cancelled(cancel)?;
                    rows.read()?;
                }
                check_cancelled(cancel)?;
                rows.finish()
            }
        }
    }
}

fn transcode(
    source: Raster,
    mut output: Raster,
    rows: Scanlines<'_>,
    transparency: Option<[u8; 3]>,
    to_jpeg: bool,
    quality: u8,
) -> Result<(&'static str, Option<Vec<u8>>)> {
    if to_jpeg {
        output.color = if source.color.color_channels() == 1 {
            PngColor::Gray
        } else {
            PngColor::Rgb
        };
        let mut pixels =
            Vec::with_capacity(output.width * output.height * output.color.channels());
        resample_rows(source, output, rows, transparency, |row| {
            pixels.extend_from_slice(row);
            Ok(())
        })?;
        return Ok((jpeg::MIME, Some(jpeg::encode(output, &pixels, quality)?)));
    }
    if transparency.is_some() {
        output.color = source.color.with_alpha();
    }
    Ok((
        PNG_MIME,
        Some(encode_png(output, |write_row| {
            resample_rows(source, output, rows, transparency, write_row)
        })?),
    ))
}

fn encode_png(
    output: Raster,
    write_rows: impl FnOnce(&mut dyn FnMut(&[u8]) -> Result<()>) -> Result<()>,
) -> Result<Vec<u8>> {
    let mut png = PNG_SIGNATURE.to_vec();
    let mut header = [0; 13];
    header[..4].copy_from_slice(&(output.width as u32).to_be_bytes());
    header[4..8].copy_from_slice(&(output.height as u32).to_be_bytes());
    header[8] = 8;
    header[9] = output.color as u8;
    append_png_chunk(&mut png, b"IHDR", &header);

    // Write the compressed payload into the output buffer and fill its length afterwards.
    let idat_start = png.len();
    png.extend_from_slice(b"\0\0\0\0IDAT");
    let mut encoder = ZlibEncoder::new(png, Compression::new(6));
    write_rows(&mut |row| {
        encoder.write_all(&[0])?;
        encoder.write_all(row)?;
        Ok(())
    })?;
    let mut png = encoder.finish()?;
    let length = u32::try_from(png.len() - idat_start - 8)
        .map_err(|_| exec_datafusion_err!("encoded PNG IDAT size overflow"))?;
    png[idat_start..idat_start + 4].copy_from_slice(&length.to_be_bytes());
    let crc = crc32(&png[idat_start + 4..]);
    png.extend_from_slice(&crc.to_be_bytes());
    append_png_chunk(&mut png, b"IEND", &[]);
    Ok(png)
}

/// An inspected PNG or a bounded decoded JPEG. PNG pixels are read by scanline.
pub(super) struct TransformImage<'a> {
    raster: Raster,
    data: TransformImageData<'a>,
}

enum TransformImageData<'a> {
    Png(Png<'a>),
    Jpeg(Vec<u8>),
}

impl<'a> TransformImage<'a> {
    pub(super) fn read(bytes: &'a [u8], decoded_limit: u64) -> Result<Self> {
        let (raster, data) = match inspect(bytes, decoded_limit)? {
            ImageDecision::Png(png) => (png.raster, TransformImageData::Png(png)),
            ImageDecision::Jpeg(raster) => {
                let pixel_bytes =
                    (raster.width * raster.height * raster.color.channels()) as u64;
                if pixel_bytes > decoded_limit {
                    return exec_err!("JPEG decoded pixels exceed {decoded_limit} bytes");
                }
                let pixels =
                    jpeg::decode(bytes, raster, decoded_limit)?.ok_or_else(|| {
                        exec_datafusion_err!("unsupported JPEG color or coding process")
                    })?;
                (raster, TransformImageData::Jpeg(pixels))
            }
            ImageDecision::Passthrough { format, .. } => {
                return exec_err!("image transforms do not support {format}");
            }
        };
        Ok(Self { raster, data })
    }

    pub(super) fn dimensions(&self) -> (usize, usize) {
        (self.raster.width, self.raster.height)
    }

    fn scanlines(&self) -> (Scanlines<'_>, Option<[u8; 3]>) {
        match &self.data {
            TransformImageData::Png(png) => {
                (Scanlines::Png(png.rows()), png.transparency)
            }
            TransformImageData::Jpeg(pixels) => (
                Scanlines::Decoded(
                    pixels.chunks_exact(self.raster.width * self.raster.color.channels()),
                ),
                None,
            ),
        }
    }

    pub(super) fn encode(
        &self,
        region: Option<(Range<usize>, Range<usize>)>,
        max_edge: usize,
        to_jpeg: bool,
        quality: u8,
        cancel: &CancellationToken,
    ) -> Result<Vec<u8>> {
        let (source, rows, transparency) = self.region_scanlines(region, cancel)?;
        let (_, encoded) = transcode(
            source,
            source.downsample(max_edge),
            rows,
            transparency,
            to_jpeg,
            quality,
        )?;
        encoded.ok_or_else(|| exec_datafusion_err!("image encoder produced no bytes"))
    }

    pub(super) fn validate(&self, cancel: &CancellationToken) -> Result<()> {
        check_cancelled(cancel)?;
        if let TransformImageData::Png(png) = &self.data {
            let mut rows = png.rows();
            for _ in 0..self.raster.height {
                check_cancelled(cancel)?;
                rows.read(false)?;
            }
            rows.finish()?;
        }
        Ok(())
    }

    pub(super) fn fit_rgb(
        &self,
        edge: usize,
        background: [u8; 3],
        cancel: &CancellationToken,
        mut write_row: impl FnMut(usize, usize, usize, &[u8]),
    ) -> Result<()> {
        let (source, rows, transparency) = self.region_scanlines(None, cancel)?;
        let mut output = source.downsample(edge);
        if transparency.is_some() {
            output.color = output.color.with_alpha();
        }
        let mut y = (edge - output.height) / 2;
        let x = (edge - output.width) / 2;
        let mut rgb = vec![0; output.width * 3];
        resample_rows(source, output, rows, transparency, |row| {
            for (input, output_pixel) in row
                .chunks_exact(output.color.channels())
                .zip(rgb.as_chunks_mut::<3>().0)
            {
                let alpha = if output.color.has_alpha() {
                    u64::from(input[output.color.color_channels()])
                } else {
                    255
                };
                for (channel, value) in output_pixel.iter_mut().enumerate() {
                    let foreground =
                        input[channel.min(output.color.color_channels() - 1)];
                    *value = rounded_average(
                        u64::from(foreground) * alpha
                            + u64::from(background[channel]) * (255 - alpha),
                        255,
                    );
                }
            }
            write_row(x, y, output.width, &rgb);
            y += 1;
            Ok(())
        })
    }

    fn region_scanlines<'b>(
        &'b self,
        region: Option<(Range<usize>, Range<usize>)>,
        cancel: &'b CancellationToken,
    ) -> Result<(Raster, Scanlines<'b>, Option<[u8; 3]>)> {
        check_cancelled(cancel)?;
        let (mut rows, transparency) = self.scanlines();
        let source = self.raster;
        let (x, y) = region.unwrap_or((0..source.width, 0..source.height));
        for _ in 0..y.start {
            check_cancelled(cancel)?;
            rows.read()?;
        }
        let channels = source.color.channels();
        Ok((
            Raster {
                width: x.len(),
                height: y.len(),
                color: source.color,
            },
            Scanlines::Region {
                rows: Box::new(rows),
                columns: (x.start * channels)..(x.end * channels),
                trailing: source.height - y.end,
                cancel,
            },
            transparency,
        ))
    }
}

pub(super) fn encode_rgb(
    width: u32,
    height: u32,
    pixels: &[u8],
    to_jpeg: bool,
    quality: u8,
) -> Result<Vec<u8>> {
    let raster = Raster {
        width: width as usize,
        height: height as usize,
        color: PngColor::Rgb,
    };
    if to_jpeg {
        jpeg::encode(raster, pixels, quality)
    } else {
        encode_png(raster, |write_row| {
            for row in pixels.chunks_exact(raster.width * 3) {
                write_row(row)?;
            }
            Ok(())
        })
    }
}

fn resample_rows(
    source: Raster,
    output: Raster,
    mut rows: Scanlines<'_>,
    transparency: Option<[u8; 3]>,
    mut write_row: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let color_channels = source.color.color_channels();
    let channels = source.color.channels();
    let output_channels = output.color.channels();
    let edges: Vec<_> = (0..=output.width)
        .map(|x| scale_floor(x, source.width, output.width) * channels)
        .collect();
    let mut sums = vec![[0u64; 4]; output.width];
    let mut row = vec![0; output.width * output_channels];
    let mut top = 0;
    for y in 0..output.height {
        let bottom = scale_floor(y + 1, source.height, output.height);
        sums.fill([0; 4]);
        for _ in top..bottom {
            let src = rows.read()?;
            for (sum, bounds) in sums.iter_mut().zip(edges.windows(2)) {
                for pixel in src[bounds[0]..bounds[1]].chunks_exact(channels) {
                    let alpha = if source.color.has_alpha() {
                        pixel[color_channels]
                    } else if transparency
                        .is_some_and(|key| pixel == &key[..color_channels])
                    {
                        0
                    } else {
                        255
                    };
                    let alpha = u64::from(alpha);
                    for (sum, value) in sum.iter_mut().take(color_channels).zip(pixel) {
                        *sum += u64::from(*value) * alpha;
                    }
                    sum[3] += alpha;
                }
            }
        }
        for ((sum, bounds), pixel) in sums
            .iter()
            .zip(edges.windows(2))
            .zip(row.chunks_exact_mut(output_channels))
        {
            let count = ((bottom - top) * ((bounds[1] - bounds[0]) / channels)) as u64;
            // Use one rounding for the area average and the white background composite.
            let (weight, white) = if output.color.has_alpha() {
                pixel[color_channels] = rounded_average(sum[3], count);
                (sum[3].max(1), 0)
            } else {
                let opaque = count * 255;
                (opaque, (opaque - sum[3]) * 255)
            };
            for (value, sum_value) in pixel.iter_mut().take(color_channels).zip(sum) {
                *value = rounded_average(*sum_value + white, weight);
            }
        }
        write_row(&row)?;
        top = bottom;
    }
    rows.finish()
}

fn scale_floor(edge: usize, source: usize, target: usize) -> usize {
    (edge as u64 * source as u64 / target as u64) as usize
}

fn rounded_average(sum: u64, count: u64) -> u8 {
    ((sum + count / 2) / count) as u8
}

struct PngRows<'a> {
    decoder: Take<ZlibDecoder<&'a [u8]>>,
    current: Vec<u8>,
    previous: Vec<u8>,
    channels: usize,
}

impl PngRows<'_> {
    fn read(&mut self, unfilter: bool) -> Result<&[u8]> {
        self.decoder.read_exact(&mut self.current).map_err(|_| {
            exec_datafusion_err!(
                "invalid PNG zlib stream or shorter than IHDR scanline length"
            )
        })?;
        let filter = self.current[0];
        if filter > 4 {
            return exec_err!("invalid PNG scanline filter");
        }
        if !unfilter {
            return Ok(&self.current[1..]);
        }
        if filter != 0 {
            let current = &mut self.current[1..];
            let previous = &self.previous[1..];
            for (i, &above) in previous.iter().enumerate() {
                let (left, corner) = i
                    .checked_sub(self.channels)
                    .map_or((0, 0), |j| (current[j], previous[j]));
                let predictor = match filter {
                    1 => left,
                    2 => above,
                    3 => u8::midpoint(left, above),
                    _ => paeth(left, above, corner),
                };
                current[i] = current[i].wrapping_add(predictor);
            }
        }
        std::mem::swap(&mut self.current, &mut self.previous);
        Ok(&self.previous[1..])
    }

    fn finish(self) -> Result<()> {
        // Read at most one extra byte to detect excess data and verify the zlib trailer.
        let extra = self
            .decoder
            .into_inner()
            .read(&mut [0])
            .map_err(|_| exec_datafusion_err!("invalid PNG zlib trailer"))?;
        if extra != 0 {
            return exec_err!("PNG zlib stream is longer than IHDR scanline length");
        }
        Ok(())
    }
}

fn paeth(left: u8, above: u8, corner: u8) -> u8 {
    let (a, b, c) = (i16::from(left), i16::from(above), i16::from(corner));
    let (da, db, dc) = ((b - c).abs(), (a - c).abs(), (a + b - 2 * c).abs());
    if da <= db && da <= dc {
        left
    } else if db <= dc {
        above
    } else {
        corner
    }
}

fn png_chunk(bytes: &[u8]) -> Option<(&[u8; 4], &[u8], &[u8])> {
    let (length, bytes) = bytes.split_first_chunk::<4>()?;
    let (kind, contents) = bytes.split_first_chunk::<4>()?;
    let length = usize::try_from(u32::from_be_bytes(*length)).ok()?;
    let (data, trailer) = contents.split_at_checked(length)?;
    let (crc, rest) = trailer.split_first_chunk::<4>()?;
    (crc32(&bytes[..4 + length]) == u32::from_be_bytes(*crc))
        .then_some((kind, data, rest))
}

fn append_png_chunk(output: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    output.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = output.len();
    output.extend_from_slice(kind);
    output.extend_from_slice(data);
    let crc = crc32(&output[start..]);
    output.extend_from_slice(&crc.to_be_bytes());
}

fn crc32(data: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut table = [0; 256];
        let mut index = 0;
        while index < table.len() {
            let mut value = index as u32;
            let mut bit = 0;
            while bit < 8 {
                value = (value >> 1) ^ (0xedb8_8320 & (value & 1).wrapping_neg());
                bit += 1;
            }
            table[index] = value;
            index += 1;
        }
        table
    };

    !data.iter().fold(u32::MAX, |crc, &byte| {
        (crc >> 8) ^ TABLE[usize::from(crc as u8 ^ byte)]
    })
}

#[cfg(test)]
mod tests;

#[cfg(all(test, feature = "session"))]
pub(super) fn panicking_jpeg_fixture() -> Vec<u8> {
    [
        include_bytes!("../../tests/fixtures/vision.jpeg").as_slice(),
        tests::PANIC_SUFFIX,
    ]
    .concat()
}
