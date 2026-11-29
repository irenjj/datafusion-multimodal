// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::ops::Range;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayBuilder, ArrayRef, AsArray, ListArray, NullBufferBuilder, StringArray,
    StringBuilder, StructArray, UInt64Builder,
};
use arrow::buffer::OffsetBuffer;
use arrow::datatypes::{DataType, Int64Type, UInt64Type};
use datafusion_common::{
    Result, ScalarValue, exec_datafusion_err, exec_err, internal_err, plan_err,
};
use datafusion_expr::{
    ColumnarValue, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility,
};

use crate::MediaRefType;

pub(crate) mod clip;
pub(crate) mod clip_op;

const DEFAULT_FRAMES: usize = 16;
const MAX_FRAMES: usize = 1024;
const MAX_SAMPLES: usize = 16 << 20;
const MAX_BOXES: usize = 4096;

type BoxType = [u8; 4];

/// Create the immutable `mp4_keyframe_refs(uri, mp4_bytes[, max_frames])` SQL function.
/// The function reads an MP4's complete `moov` box and returns byte ranges in the
/// original object as a list of fields carrying the [`MediaRefType`] extension.
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub fn mp4_keyframe_refs_udf() -> Arc<ScalarUDF> {
    Arc::new(ScalarUDF::new_from_impl(KeyframeRefs {
        signature: Signature::user_defined(Volatility::Immutable),
    }))
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct KeyframeRefs {
    signature: Signature,
}

fn list_type() -> Result<DataType> {
    Ok(DataType::List(Arc::new(MediaRefType::field(
        "item", false,
    )?)))
}

impl ScalarUDFImpl for KeyframeRefs {
    fn name(&self) -> &str {
        "mp4_keyframe_refs"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, args: &[DataType]) -> Result<Vec<DataType>> {
        let [uri, bytes, limit @ ..] = args else {
            return plan_err!(
                "mp4_keyframe_refs requires uri, mp4_bytes, and optional max_frames"
            );
        };
        let uri = match uri {
            DataType::Null => DataType::Utf8,
            uri if uri.is_string() => uri.clone(),
            _ => return plan_err!("mp4_keyframe_refs uri must be a string"),
        };
        let bytes = match bytes {
            DataType::Null => DataType::Binary,
            DataType::Binary | DataType::LargeBinary | DataType::BinaryView => {
                bytes.clone()
            }
            _ => {
                return plan_err!(
                    "mp4_keyframe_refs mp4_bytes must be Binary, LargeBinary, or BinaryView"
                );
            }
        };
        let mut types = vec![uri, bytes];
        match limit {
            [] => {}
            [
                DataType::Null
                | DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64,
            ] => types.push(DataType::Int64),
            [
                DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64,
            ] => types.push(DataType::UInt64),
            [_] => return plan_err!("mp4_keyframe_refs max_frames must be an integer"),
            _ => return plan_err!("mp4_keyframe_refs accepts two or three arguments"),
        }
        Ok(types)
    }

    fn return_type(&self, _args: &[DataType]) -> Result<DataType> {
        list_type()
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [uri, bytes, limit @ ..] = args.args.as_slice() else {
            return internal_err!("mp4_keyframe_refs arguments were not validated");
        };
        let scalar = args
            .args
            .iter()
            .all(|arg| matches!(arg, ColumnarValue::Scalar(_)));
        let len = if scalar { 1 } else { args.number_rows };
        let uri = Input::new(uri, len)?;
        let bytes = Input::new(bytes, len)?;
        let limit = limit.first().map(|arg| Input::new(arg, len)).transpose()?;
        let DataType::List(item) = args.return_field.data_type() else {
            return internal_err!("mp4_keyframe_refs expected a list return type");
        };
        let DataType::Struct(fields) = item.data_type() else {
            return internal_err!("mp4_keyframe_refs expected a struct list element");
        };
        let mut offset = UInt64Builder::new();
        let mut length = UInt64Builder::new();
        let mut uris = StringBuilder::new();
        let mut mimes = StringBuilder::new();
        let mut offsets = vec![0];
        let mut nulls = NullBufferBuilder::new(len);
        for row in 0..len {
            let uri_row = uri.index(row);
            let bytes_row = bytes.index(row);
            if uri.values.is_null(uri_row) || bytes.values.is_null(bytes_row) {
                nulls.append_null();
            } else {
                let uri = match uri.values.data_type() {
                    DataType::Utf8 => uri.values.as_string::<i32>().value(uri_row),
                    DataType::LargeUtf8 => uri.values.as_string::<i64>().value(uri_row),
                    DataType::Utf8View => uri.values.as_string_view().value(uri_row),
                    _ => return internal_err!("mp4_keyframe_refs expected a string uri"),
                };
                let bytes = match bytes.values.data_type() {
                    DataType::Binary => bytes.values.as_binary::<i32>().value(bytes_row),
                    DataType::LargeBinary => {
                        bytes.values.as_binary::<i64>().value(bytes_row)
                    }
                    DataType::BinaryView => {
                        bytes.values.as_binary_view().value(bytes_row)
                    }
                    _ => {
                        return internal_err!(
                            "mp4_keyframe_refs expected binary mp4_bytes"
                        );
                    }
                };
                if uri.trim().is_empty() {
                    return exec_err!("mp4_keyframe_refs URI must not be blank");
                }
                let max_frames = limit
                    .as_ref()
                    .map_or(Ok(DEFAULT_FRAMES), |limit| limit.max_frames(row))?;
                let (mime, ranges) = keyframe_ranges(bytes, max_frames)?;
                check_arrow_capacity(offset.len(), 1, ranges.len())?;
                check_arrow_capacity(uris.values_slice().len(), uri.len(), ranges.len())?;
                check_arrow_capacity(
                    mimes.values_slice().len(),
                    mime.len(),
                    ranges.len(),
                )?;
                for range in ranges {
                    uris.append_value(uri);
                    mimes.append_value(mime);
                    offset.append_value(range.start);
                    let bytes = range.end.checked_sub(range.start).ok_or_else(|| {
                        exec_datafusion_err!("invalid MP4 sample byte range")
                    })?;
                    length.append_value(bytes);
                }
                nulls.append_non_null();
            }
            offsets
                .push(i32::try_from(offset.len()).map_err(|_| arrow_capacity_error())?);
        }
        let etag = StringArray::new_null(offset.len());
        let values = StructArray::try_new(
            fields.clone(),
            vec![
                Arc::new(uris.finish()),
                Arc::new(offset.finish()),
                Arc::new(length.finish()),
                Arc::new(etag),
                Arc::new(mimes.finish()),
            ],
            None,
        )?;
        let list = ListArray::try_new(
            Arc::clone(item),
            OffsetBuffer::new(offsets.into()),
            Arc::new(values),
            nulls.finish(),
        )?;
        if scalar {
            Ok(ScalarValue::try_from_array(&list, 0)?.into())
        } else {
            Ok(ColumnarValue::Array(Arc::new(list)))
        }
    }
}

fn arrow_capacity_error() -> datafusion_common::DataFusionError {
    exec_datafusion_err!("mp4_keyframe_refs output exceeds Arrow offset limits")
}

fn check_arrow_capacity(used: usize, bytes: usize, count: usize) -> Result<()> {
    bytes
        .checked_mul(count)
        .and_then(|added| used.checked_add(added))
        .and_then(|size| i32::try_from(size).ok())
        .ok_or_else(arrow_capacity_error)?;
    Ok(())
}

struct Input {
    values: ArrayRef,
    scalar: bool,
}

impl Input {
    fn new(arg: &ColumnarValue, rows: usize) -> Result<Self> {
        let scalar = matches!(arg, ColumnarValue::Scalar(_));
        // Large binary literals are shared across rows without broadcasting their bytes.
        let values = arg.to_array_of_size(if scalar { 1 } else { rows })?;
        Ok(Self { values, scalar })
    }

    fn index(&self, row: usize) -> usize {
        if self.scalar { 0 } else { row }
    }

    fn max_frames(&self, row: usize) -> Result<usize> {
        let index = self.index(row);
        let value = if self.values.is_null(index) {
            None
        } else {
            match self.values.data_type() {
                DataType::Int64 => {
                    u64::try_from(self.values.as_primitive::<Int64Type>().value(index))
                        .ok()
                }
                DataType::UInt64 => {
                    Some(self.values.as_primitive::<UInt64Type>().value(index))
                }
                _ => {
                    return internal_err!(
                        "mp4_keyframe_refs expected an integer max_frames"
                    );
                }
            }
        };
        value
            .and_then(|value| usize::try_from(value).ok())
            .filter(|value| (1..=MAX_FRAMES).contains(value))
            .ok_or_else(|| {
                exec_datafusion_err!(
                    "mp4_keyframe_refs max_frames must be between 1 and {MAX_FRAMES}"
                )
            })
    }
}

struct Atom<'a> {
    kind: &'a BoxType,
    body: &'a [u8],
}

impl<'a> Atom<'a> {
    fn take(bytes: &'a [u8]) -> Result<(Self, &'a [u8])> {
        let (kind, size, header) = Self::header(bytes, bytes.len() as u64)?;
        let size = usize::try_from(size)
            .map_err(|_| exec_datafusion_err!("MP4 box size does not fit in memory"))?;
        let Some((contents, rest)) = bytes.split_at_checked(size) else {
            return exec_err!("MP4 box size exceeds its containing buffer");
        };
        Ok((
            Self {
                kind,
                body: &contents[header..],
            },
            rest,
        ))
    }

    fn header(bytes: &'a [u8], remaining: u64) -> Result<(&'a BoxType, u64, usize)> {
        let Some((size, bytes_after_size)) = bytes.split_first_chunk::<4>() else {
            return exec_err!("truncated MP4 box size");
        };
        let Some((kind, body)) = bytes_after_size.split_first_chunk::<4>() else {
            return exec_err!("truncated MP4 box type");
        };
        let (size, header) = match u32::from_be_bytes(*size) {
            0 => (remaining, 8),
            1 => {
                let Some(size) = body.first_chunk::<8>() else {
                    return exec_err!("truncated MP4 box largesize");
                };
                (u64::from_be_bytes(*size), 16)
            }
            size => (u64::from(size), 8),
        };
        let header = header + if kind == b"uuid" { 16 } else { 0 };
        if size < header as u64 {
            return exec_err!("MP4 box size is smaller than its header");
        }
        if size > remaining {
            return exec_err!("MP4 box size exceeds its containing buffer");
        }
        Ok((kind, size, header))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Container {
    Root,
    Movie,
    Track,
    Edit,
    Media,
    MediaInfo,
    DataInfo,
    Samples,
}

struct Boxes<'a> {
    rest: &'a [u8],
    parent: Container,
    seen: usize,
}

impl<'a> Boxes<'a> {
    fn new(parent: Container, rest: &'a [u8]) -> Self {
        Self {
            rest,
            parent,
            seen: 0,
        }
    }

    fn next(&mut self) -> Result<Option<Atom<'a>>> {
        if self.rest.is_empty() {
            return Ok(None);
        }
        if self.seen >= MAX_BOXES {
            return exec_err!("too many boxes in an MP4 container");
        }
        let (atom, rest) = Atom::take(self.rest)?;
        let parent = match atom.kind {
            b"moov" => Container::Root,
            b"trak" => Container::Movie,
            b"mdia" => Container::Track,
            b"minf" => Container::Media,
            b"stbl" => Container::MediaInfo,
            _ => self.parent,
        };
        if parent != self.parent {
            return exec_err!("invalid nesting in MP4 containers");
        }
        self.rest = rest;
        self.seen += 1;
        Ok(Some(atom))
    }

    fn find<const N: usize>(
        mut self,
        kinds: [&BoxType; N],
    ) -> Result<[Option<&'a [u8]>; N]> {
        let mut found = [None; N];
        while let Some(atom) = self.next()? {
            if let Some(i) = kinds.iter().position(|&kind| atom.kind == kind)
                && found[i].replace(atom.body).is_some()
            {
                return exec_err!("duplicate MP4 box in a container");
            }
        }
        Ok(found)
    }
}

fn moov(bytes: &[u8]) -> Result<&[u8]> {
    let mut root = Boxes::new(Container::Root, bytes);
    let aligned = loop {
        match root.next() {
            Ok(Some(Atom {
                kind: b"moov",
                body,
            })) => return Ok(body),
            Ok(Some(_)) => {}
            Ok(None) => break exec_err!("MP4 moov box is missing"),
            Err(err) => break Err(err),
        }
    };
    if matches!(
        bytes.get(4..8),
        Some(
            b"ftyp"
                | b"styp"
                | b"moov"
                | b"moof"
                | b"mdat"
                | b"free"
                | b"skip"
                | b"wide"
                | b"uuid"
                | b"sidx"
                | b"mfra"
                | b"pdin"
                | b"meta"
        )
    ) {
        return aligned;
    }

    // A tail range may start in the last media payload, before the complete moov box.
    let mut found = None;
    for (count, (i, _)) in bytes
        .windows(4)
        .enumerate()
        .skip(4)
        .filter(|(_, tag)| *tag == b"moov")
        .enumerate()
    {
        if count >= MAX_BOXES {
            return exec_err!("too many MP4 moov candidates");
        }
        if let Some(start) = i.checked_sub(4)
            && let Some(candidate) = bytes.get(start..)
            && let Ok((atom, _)) = Atom::take(candidate)
            && found.replace(atom.body).is_some()
        {
            return exec_err!("ambiguous MP4 moov box in tail");
        }
    }
    found.map_or(aligned, Ok)
}

fn video_sample_table(movie: &[u8]) -> Result<Option<&[u8]>> {
    let mut tracks = Boxes::new(Container::Movie, movie);
    while let Some(track) = tracks.next()? {
        if track.kind != b"trak" {
            continue;
        }
        let [media] = Boxes::new(Container::Track, track.body).find([b"mdia"])?;
        let [handler, info] =
            Boxes::new(Container::Media, required(media)?).find([b"hdlr", b"minf"])?;
        let Some(handler) = required(handler)?.get(8..12) else {
            return exec_err!("truncated MP4 hdlr box");
        };
        if handler == b"vide" {
            let [samples] =
                Boxes::new(Container::MediaInfo, required(info)?).find([b"stbl"])?;
            // Check the remaining movie children as well, including their sizes.
            while tracks.next()?.is_some() {}
            return Ok(Some(required(samples)?));
        }
    }
    Ok(None)
}

fn required(body: Option<&[u8]>) -> Result<&[u8]> {
    body.ok_or_else(|| exec_datafusion_err!("MP4 is missing a required box"))
}

fn word(bytes: &[u8]) -> Result<u32> {
    bytes
        .first_chunk::<4>()
        .copied()
        .map(u32::from_be_bytes)
        .ok_or_else(|| exec_datafusion_err!("truncated MP4 sample table header"))
}

fn full_box(body: &[u8]) -> Result<&[u8]> {
    body.strip_prefix(&[0; 4])
        .ok_or_else(|| exec_datafusion_err!("invalid MP4 sample table version or flags"))
}

fn entries<const N: usize>(count: usize, data: &[u8]) -> Result<&[[u8; N]]> {
    let (rows, extra) = data.as_chunks::<N>();
    if rows.len() != count || !extra.is_empty() {
        return exec_err!("MP4 sample table entry count disagrees with its length");
    }
    Ok(rows)
}

fn table<const N: usize>(body: &[u8]) -> Result<&[[u8; N]]> {
    let data = full_box(body)?;
    let count = word(data)? as usize;
    entries(count, &data[4..])
}

fn descriptions(body: &[u8]) -> Result<(&'static str, usize)> {
    let data = full_box(body)?;
    let count = word(data)? as usize;
    let mut data = &data[4..];
    if count > MAX_BOXES || count > data.len() / 8 {
        return exec_err!("invalid MP4 sample description count");
    }
    let mut mime = "application/octet-stream";
    for i in 0..count {
        let (description, rest) = Atom::take(data)?;
        data = rest;
        if i == 0 {
            mime = match description.kind {
                b"mjpg" | b"jpeg" | b"MJPG" => "image/jpeg",
                b"avc1" | b"avc3" => "video/h264",
                b"hvc1" | b"hev1" => "video/hevc",
                _ => "application/octet-stream",
            };
        }
    }
    if !data.is_empty() {
        return exec_err!("MP4 sample description count disagrees with its length");
    }
    Ok((mime, count))
}

#[derive(Clone, Copy)]
enum Sizes<'a> {
    Uniform(u64),
    PerSample(&'a [[u8; 4]]),
}

impl<'a> Sizes<'a> {
    fn read(body: &'a [u8]) -> Result<(usize, Self)> {
        let data = full_box(body)?;
        let size = word(data)?;
        let count = word(&data[4..])? as usize;
        if count > MAX_SAMPLES {
            return exec_err!("MP4 sample count exceeds {MAX_SAMPLES}");
        }
        let data = &data[8..];
        let sizes = if size == 0 {
            Self::PerSample(entries(count, data)?)
        } else if data.is_empty() {
            Self::Uniform(u64::from(size))
        } else {
            return exec_err!("uniform MP4 sample sizes must omit per-sample sizes");
        };
        Ok((count, sizes))
    }

    fn advance(&self, offset: u64, positions: Range<usize>) -> Result<u64> {
        let overflow = || exec_datafusion_err!("MP4 sample byte range overflows u64");
        match self {
            Self::Uniform(size) => {
                let bytes = size
                    .checked_mul(positions.len() as u64)
                    .ok_or_else(overflow)?;
                offset.checked_add(bytes).ok_or_else(overflow)
            }
            Self::PerSample(rows) => {
                let rows = rows.get(positions).ok_or_else(|| {
                    exec_datafusion_err!("MP4 sample index is out of range")
                })?;
                rows.iter().try_fold(offset, |offset, row| {
                    offset
                        .checked_add(u64::from(u32::from_be_bytes(*row)))
                        .ok_or_else(overflow)
                })
            }
        }
    }
}

#[derive(Clone, Copy)]
enum ChunkOffsets<'a> {
    Short(&'a [[u8; 4]]),
    Wide(&'a [[u8; 8]]),
}

impl ChunkOffsets<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Short(rows) => rows.len(),
            Self::Wide(rows) => rows.len(),
        }
    }

    fn offset(&self, chunk: usize) -> Result<u64> {
        match self {
            Self::Short(rows) => rows
                .get(chunk)
                .map(|&row| u64::from(u32::from_be_bytes(row))),
            Self::Wide(rows) => rows.get(chunk).map(|&row| u64::from_be_bytes(row)),
        }
        .ok_or_else(|| exec_datafusion_err!("MP4 chunk offset index is out of range"))
    }
}

fn select_samples(
    count: usize,
    sync: Option<&[[u8; 4]]>,
    max_frames: usize,
) -> Result<Vec<usize>> {
    if let Some(sync) = sync {
        validate_sync_samples(count, sync)?;
    }
    let total = sync.map_or(count, <[_]>::len);
    let selected = total.min(max_frames);
    (0..selected)
        .map(|i| {
            let index = (i as u64)
                .checked_mul(total as u64)
                .ok_or_else(|| exec_datafusion_err!("MP4 sync sample index overflow"))?
                / selected as u64;
            if let Some(sync) = sync {
                let row = sync.get(index as usize).ok_or_else(|| {
                    exec_datafusion_err!("MP4 sync sample index is out of range")
                })?;
                let sample =
                    u32::from_be_bytes(*row).checked_sub(1).ok_or_else(|| {
                        exec_datafusion_err!("MP4 sync sample numbers start at one")
                    })?;
                Ok(sample as usize)
            } else {
                Ok(index as usize)
            }
        })
        .collect()
}

fn validate_sync_samples(count: usize, sync: &[[u8; 4]]) -> Result<()> {
    let mut previous = 0;
    for &entry in sync {
        let sample = u32::from_be_bytes(entry) as usize;
        if sample <= previous || sample > count {
            return exec_err!(
                "MP4 sync sample numbers must increase and refer to existing samples"
            );
        }
        previous = sample;
    }
    Ok(())
}

fn first_chunk(entry: &[u8; 12]) -> Result<usize> {
    word(entry)?
        .checked_sub(1)
        .map(|index| index as usize)
        .ok_or_else(|| exec_datafusion_err!("MP4 first_chunk must start at one"))
}

struct SampleLocation {
    range: Range<u64>,
    description: u32,
}

fn chunk_ranges(
    samples_to_chunks: &[[u8; 12]],
    chunks: ChunkOffsets<'_>,
    description_count: usize,
    sample_count: usize,
    sizes: Sizes<'_>,
    selected: impl ExactSizeIterator<Item = usize>,
    media_data: Option<&[Range<u64>]>,
) -> Result<Vec<SampleLocation>> {
    let mut ranges = Vec::with_capacity(selected.len());
    let mut selected = selected.peekable();
    let mut sample = 0usize;
    let mut first = 0usize;
    let mut runs = samples_to_chunks.iter().peekable();
    while let Some(run) = runs.next() {
        if first_chunk(run)? != first {
            return exec_err!("MP4 first_chunk must start at one");
        }
        let end = runs
            .peek()
            .map_or(Ok(chunks.len()), |next| first_chunk(next))?;
        if end <= first || end > chunks.len() {
            return exec_err!(
                "MP4 first_chunk must increase and refer to existing chunks"
            );
        }
        let per_chunk = word(&run[4..])? as usize;
        let description = word(&run[8..])?;
        if per_chunk == 0 || !(1..=description_count).contains(&(description as usize)) {
            return exec_err!("invalid MP4 sample-to-chunk entry");
        }
        for chunk in first..end {
            let sample_end = sample
                .checked_add(per_chunk)
                .filter(|&end| end <= sample_count)
                .ok_or_else(|| {
                    exec_datafusion_err!(
                        "MP4 chunk samples exceed the declared sample count"
                    )
                })?;
            let mut offset = chunks.offset(chunk)?;
            let chunk_start = offset;
            while let Some(index) = selected.next_if(|&index| index < sample_end) {
                let start = sizes.advance(offset, sample..index)?;
                sample = index
                    .checked_add(1)
                    .ok_or_else(|| exec_datafusion_err!("MP4 sample index overflow"))?;
                offset = sizes.advance(start, index..sample)?;
                ranges.push(SampleLocation {
                    range: start..offset,
                    description,
                });
            }
            // Include unselected samples in overflow checks, even after the last selection.
            let chunk_end = sizes.advance(offset, sample..sample_end)?;
            if let Some(media_data) = media_data {
                let index = media_data.partition_point(|mdat| mdat.end <= chunk_start);
                if !media_data.get(index).is_some_and(|mdat| {
                    mdat.start <= chunk_start && chunk_end <= mdat.end
                }) {
                    return exec_err!("MP4 chunk byte range is outside its mdat payload");
                }
            }
            sample = sample_end;
        }
        first = end;
    }
    if first != chunks.len() || sample != sample_count {
        return exec_err!("MP4 chunk table does not cover the declared samples");
    }
    Ok(ranges)
}

fn keyframe_ranges(
    bytes: &[u8],
    max_frames: usize,
) -> Result<(&'static str, Vec<Range<u64>>)> {
    let Some(samples) = video_sample_table(moov(bytes)?)? else {
        return Ok(("application/octet-stream", Vec::new()));
    };
    let [stsd, stss, stsc, stsz, stz2, stco, co64] =
        Boxes::new(Container::Samples, samples).find([
            b"stsd", b"stss", b"stsc", b"stsz", b"stz2", b"stco", b"co64",
        ])?;
    if stz2.is_some() {
        return exec_err!("compact MP4 sample sizes (stz2) are unsupported");
    }
    let (count, sizes) = Sizes::read(required(stsz)?)?;
    let (mime, description_count) = stsd
        .map(descriptions)
        .transpose()?
        .unwrap_or(("application/octet-stream", 0));
    let chunks = match (stco, co64) {
        (Some(stco), None) => ChunkOffsets::Short(table(stco)?),
        (None, Some(co64)) => ChunkOffsets::Wide(table(co64)?),
        (None, None) => ChunkOffsets::Short(&[]),
        (Some(_), Some(_)) => {
            return exec_err!("MP4 must use only one chunk offset table");
        }
    };
    let samples_to_chunks = stsc.map(table::<12>).transpose()?.unwrap_or_default();
    let sync = stss.map(table::<4>).transpose()?;
    let selected = select_samples(count, sync, max_frames)?;
    let ranges = chunk_ranges(
        samples_to_chunks,
        chunks,
        description_count,
        count,
        sizes,
        selected.into_iter(),
        None,
    )?;
    Ok((
        mime,
        ranges.into_iter().map(|sample| sample.range).collect(),
    ))
}

#[cfg(test)]
mod tests;
