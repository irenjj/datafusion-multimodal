// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use datafusion_common::{Result, exec_datafusion_err, exec_err};
use jpeg_decoder::{CodingProcess, Decoder, ImageInfo, PixelFormat};
use jpeg_encoder::{ColorType, Encoder};

use super::{PngColor, Raster, checked_pixels};

pub(super) const MIME: &str = "image/jpeg";
const MAX_SCANS: usize = 128;

#[derive(Debug)]
pub(super) struct Header {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) color: Option<PngColor>,
}

pub(super) fn jpeg_dimensions(bytes: &[u8]) -> Option<Header> {
    let mut segments = bytes.strip_prefix(b"\xff\xd8")?;
    let mut frame = None;
    let mut in_scan = false;
    let mut scan_has_data = false;
    let mut scans = 0;
    loop {
        if in_scan {
            let offset = segments.iter().position(|&byte| byte == 0xff)?;
            scan_has_data |= offset != 0;
            segments = segments.get(offset..)?;
        }
        let rest = segments.strip_prefix(b"\xff")?;
        let start = rest.iter().position(|&byte| byte != 0xff)?;
        let (&marker, rest) = rest.get(start..)?.split_first()?;
        match marker {
            0x00 if in_scan => {
                scan_has_data = true;
                segments = rest;
                continue;
            }
            _ if in_scan && !scan_has_data => return None,
            0xd0..=0xd7 if in_scan => {
                segments = rest;
                continue;
            }
            0xd9 if scans != 0 => return frame.map(|(header, _)| header),
            0x00 | 0xd0..=0xd9 => return None,
            0x01 => {
                segments = rest;
                continue;
            }
            _ => {}
        }
        in_scan = false;
        let length = usize::from(u16::from_be_bytes(*rest.first_chunk::<2>()?));
        let header = rest.get(2..length)?;
        segments = rest.get(length..)?;
        match marker {
            0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf => {
                let &[precision, h1, h2, w1, w2, channels, ref entries @ ..] = header
                else {
                    return None;
                };
                if frame.is_some()
                    || channels == 0
                    || entries.len() != usize::from(channels) * 3
                {
                    return None;
                }
                let valid_precision = match marker {
                    0xc0 => precision == 8,
                    0xc3 | 0xc7 | 0xcb | 0xcf => (2..=16).contains(&precision),
                    _ => matches!(precision, 8 | 12),
                };
                if !valid_precision {
                    return None;
                }
                let mut ids = [false; 256];
                for &[id, sampling, table] in entries.as_chunks::<3>().0 {
                    if std::mem::replace(&mut ids[usize::from(id)], true)
                        || !(1..=4).contains(&(sampling >> 4))
                        || !(1..=4).contains(&(sampling & 0x0f))
                        || table > 3
                    {
                        return None;
                    }
                }
                let color = if matches!(marker, 0xc0..=0xc2) && precision == 8 {
                    match channels {
                        1 => Some(PngColor::Gray),
                        3 => Some(PngColor::Rgb),
                        _ => None,
                    }
                } else {
                    None
                };
                frame = Some((
                    Header {
                        width: u32::from(u16::from_be_bytes([w1, w2])),
                        height: u32::from(u16::from_be_bytes([h1, h2])),
                        color,
                    },
                    ids,
                ));
            }
            0xda => {
                let (frame, ids) = frame.as_ref()?;
                scans += 1;
                if frame.color.is_some() && scans > MAX_SCANS {
                    return None;
                }
                let (&channels, rest) = header.split_first()?;
                let entry_bytes = usize::from(channels) * 2;
                if channels == 0 || rest.len() != entry_bytes + 3 {
                    return None;
                }
                let mut unused_ids = *ids;
                for &[id, _] in rest.get(..entry_bytes)?.as_chunks::<2>().0 {
                    if !std::mem::replace(&mut unused_ids[usize::from(id)], false) {
                        return None;
                    }
                }
                in_scan = true;
                scan_has_data = false;
            }
            _ => {}
        }
    }
}

pub(super) fn decode(
    bytes: &[u8],
    source: Raster,
    max_media_bytes: u64,
) -> Result<Option<Vec<u8>>> {
    #[cfg(test)]
    assert!(
        !bytes.ends_with(super::tests::PANIC_SUFFIX),
        "test-only JPEG decoder panic"
    );

    let mut decoder = Decoder::new(bytes);
    decoder
        .read_info()
        .map_err(|_| exec_datafusion_err!("invalid JPEG decoder header"))?;
    let header = decoder
        .info()
        .ok_or_else(|| exec_datafusion_err!("missing JPEG decoder header"))?;
    if usize::from(header.width) != source.width
        || usize::from(header.height) != source.height
    {
        return exec_err!("JPEG decoder dimensions disagree with the frame header");
    }
    let pixel_count =
        checked_pixels(header.width.into(), header.height.into(), max_media_bytes)?;
    let channels = match header.pixel_format {
        PixelFormat::L8 => 1,
        PixelFormat::RGB24 => 3,
        PixelFormat::L16 | PixelFormat::CMYK32 => return Ok(None),
    };
    if header.coding_process == CodingProcess::Lossless {
        return Ok(None);
    }
    if channels != source.color.channels() {
        return exec_err!("JPEG decoder channels disagree with the frame header");
    }
    let expected_len = pixel_count as usize * channels;
    decoder.set_max_decoding_buffer_size(expected_len);
    let pixels = decoder
        .decode()
        .map_err(|_| exec_datafusion_err!("invalid or truncated JPEG image"))?;
    validate_decoded(decoder.info(), header, pixels.len(), expected_len)?;
    Ok(Some(pixels))
}

fn validate_decoded(
    decoded: Option<ImageInfo>,
    header: ImageInfo,
    decoded_len: usize,
    expected_len: usize,
) -> Result<()> {
    if decoded.is_none_or(|image| {
        image.width != header.width
            || image.height != header.height
            || image.pixel_format != header.pixel_format
    }) || decoded_len != expected_len
    {
        return exec_err!("JPEG decoded image disagrees with its frame header");
    }
    Ok(())
}

pub(super) fn encode(output: Raster, pixels: &[u8], quality: u8) -> Result<Vec<u8>> {
    let width = u16::try_from(output.width)
        .map_err(|_| exec_datafusion_err!("image width exceeds the JPEG limit"))?;
    let height = u16::try_from(output.height)
        .map_err(|_| exec_datafusion_err!("image height exceeds the JPEG limit"))?;
    let color = if output.color == PngColor::Gray {
        ColorType::Luma
    } else {
        ColorType::Rgb
    };
    let mut bytes = Vec::new();
    Encoder::new(&mut bytes, quality)
        .encode(pixels, width, height, color)
        .map_err(|_| exec_datafusion_err!("could not encode JPEG image"))?;
    Ok(bytes)
}

#[cfg(test)]
#[test]
fn rejects_inconsistent_decoded_jpeg_metadata_and_length() {
    let header = ImageInfo {
        width: 8,
        height: 16,
        pixel_format: PixelFormat::L8,
        coding_process: CodingProcess::DctSequential,
    };
    for decoded in [
        None,
        Some(ImageInfo {
            width: 16,
            ..header
        }),
        Some(ImageInfo {
            height: 8,
            ..header
        }),
        Some(ImageInfo {
            pixel_format: PixelFormat::RGB24,
            ..header
        }),
    ] {
        assert!(matches!(
            validate_decoded(decoded, header, 128, 128),
            Err(datafusion_common::DataFusionError::Execution(_))
        ));
    }
    assert!(matches!(
        validate_decoded(Some(header), header, 127, 128),
        Err(datafusion_common::DataFusionError::Execution(_))
    ));
    validate_decoded(Some(header), header, 128, 128).unwrap();
}

#[cfg(test)]
#[test]
fn rejects_excessive_jpeg_scans_before_decoding_pixels() {
    let mut encoded = Vec::new();
    Encoder::new(&mut encoded, 85)
        .encode(&[128; 64], 8, 8, ColorType::Luma)
        .unwrap();
    let scan_start = encoded
        .windows(2)
        .position(|pair| pair == b"\xff\xda")
        .unwrap();
    let scans = &encoded[scan_start..encoded.len() - 2];
    let at_limit = [
        &encoded[..scan_start],
        &scans.repeat(MAX_SCANS),
        b"\xff\xd9",
    ]
    .concat();
    assert!(jpeg_dimensions(&at_limit).is_some());
    let over_limit = [
        &encoded[..scan_start],
        &scans.repeat(MAX_SCANS + 1),
        b"\xff\xd9",
    ]
    .concat();
    assert!(jpeg_dimensions(&over_limit).is_none());
}
