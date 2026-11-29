// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Sample-table MP4 remuxing. Compressed samples and codec configuration are copied verbatim.

use std::ops::Range;

use datafusion_common::{Result, exec_datafusion_err, exec_err};
use serde::Deserialize;

use super::{
    Atom, Boxes, ChunkOffsets, Container, MAX_BOXES, SampleLocation, Sizes, chunk_ranges,
    full_box, required, table, validate_sync_samples, word,
};

mod mux;
mod timing;

use mux::{DurationHeader, remux};
use timing::{Clock, Timeline, ceil_div, scaled};

const DEFAULT_CLIP_BYTES: u64 = 32 << 20;
const MAX_CLIP_BYTES: u64 = 128 << 20;
const MAX_CLIP_SAMPLES: usize = 65_536;

#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct ClipOptions {
    /// Maximum size of the complete remuxed container, including metadata.
    pub max_clip_bytes: u64,
    /// Maximum total source samples across the retained tracks.
    pub max_samples: usize,
    /// Keep overlapping audio tracks and align them to the clipped video.
    pub keep_audio: bool,
}

impl Default for ClipOptions {
    fn default() -> Self {
        Self {
            max_clip_bytes: DEFAULT_CLIP_BYTES,
            max_samples: MAX_CLIP_SAMPLES,
            keep_audio: false,
        }
    }
}

impl ClipOptions {
    fn validate(&self) -> Result<()> {
        if !(1..=MAX_CLIP_BYTES).contains(&self.max_clip_bytes) {
            return exec_err!(
                "MP4 max_clip_bytes must be between 1 and {MAX_CLIP_BYTES}"
            );
        }
        if !(1..=MAX_CLIP_SAMPLES).contains(&self.max_samples) {
            return exec_err!("MP4 max_samples must be between 1 and {MAX_CLIP_SAMPLES}");
        }
        Ok(())
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum MoovLocation {
    Head { offset: u64, len: u64 },
    Tail { offset: u64, len: u64 },
}

/// Locate a complete top-level moov in one of two ranges from the same object.
/// Head starts at 0 and tail ends at object_len. Box headers must be reachable
/// from the head so that a moov-like sequence inside a media payload is ignored.
pub(crate) fn probe_moov(
    head: &[u8],
    tail: &[u8],
    object_len: u64,
) -> Result<MoovLocation> {
    let tail_start = object_len.checked_sub(tail.len() as u64);
    let Some(tail_start) = tail_start.filter(|_| head.len() as u64 <= object_len) else {
        return exec_err!("MP4 probe ranges exceed the object length");
    };
    let mut offset = 0;
    for _ in 0..MAX_BOXES {
        if offset == object_len {
            break;
        }
        let head = usize::try_from(offset).ok().and_then(|i| head.get(i..));
        let tail = offset.checked_sub(tail_start).map(|i| &tail[i as usize..]);
        // The ranges may overlap. Read the header from the longer available suffix.
        let Some(bytes) = head.into_iter().chain(tail).max_by_key(|b| b.len()) else {
            break;
        };
        if bytes.len() < 8 || (bytes.starts_with(&1u32.to_be_bytes()) && bytes.len() < 16)
        {
            break;
        }
        let (kind, len, _) = Atom::header(bytes, object_len - offset)?;
        if kind == b"moov" {
            if head.is_some_and(|b| b.len() as u64 >= len) {
                return Ok(MoovLocation::Head { offset, len });
            }
            if tail.is_some_and(|b| b.len() as u64 >= len) {
                return Ok(MoovLocation::Tail { offset, len });
            }
            break;
        }
        offset += len;
    }
    exec_err!(
        "MP4 probe could not locate a complete top-level moov in the supplied ranges"
    )
}

/// Remux a presentation window from the first video track. The window starts
/// at a usable sync sample and includes whole presentation intervals at its end.
/// An end past the visible video duration is an error.
pub(crate) fn clip(
    input: &[u8],
    start_ms: u64,
    end_ms: u64,
    options: &ClipOptions,
) -> Result<Vec<u8>> {
    options.validate()?;
    if start_ms >= end_ms {
        return exec_err!("MP4 clip start_ms must be less than end_ms");
    }
    let source = Source::read(input)?;
    let [mvhd, mvex] =
        Boxes::new(Container::Movie, source.movie).find([b"mvhd", b"mvex"])?;
    if mvex.is_some() {
        return exec_err!("fragmented MP4 is unsupported");
    }
    let movie_header = DurationHeader::read(b"mvhd", required(mvhd)?)?;
    let movie_scale = movie_header.timescale()?;
    let (video, audio) = read_tracks(source.movie, movie_scale, options)?;
    let video_window = video.video_window(start_ms, end_ms)?;
    // The window positions are in units of 1 / (movie_scale * video_scale).
    let video_scale = video.clock.media_scale;
    let duration = ceil_div(
        video_window.visible.end - video_window.visible.start,
        video_scale,
    );
    let mut tracks = Vec::with_capacity(1 + audio.len());
    let visible = video_window.visible.clone();
    tracks.push(video.select(video_window, 0, duration, &source.media_data)?);
    for track in audio {
        if let Some(track) =
            track.select_audio(&visible, video_scale, &source.media_data)?
        {
            tracks.push(track);
        }
    }
    remux(
        input,
        source.file_type,
        &movie_header,
        &tracks,
        options.max_clip_bytes as usize,
    )
}

struct Source<'a> {
    file_type: &'a [u8],
    movie: &'a [u8],
    media_data: Vec<Range<u64>>,
}

impl<'a> Source<'a> {
    fn read(input: &'a [u8]) -> Result<Self> {
        let MoovLocation::Head { offset, len } =
            probe_moov(input, &[], input.len() as u64)?
        else {
            return exec_err!("MP4 moov is outside the input");
        };
        let (movie, _) = Atom::take(&input[offset as usize..(offset + len) as usize])?;
        let mut root = Boxes::new(Container::Root, input);
        let mut file_type = None;
        let mut seen_movie = false;
        let mut media_data = Vec::new();
        while let Some(atom) = root.next()? {
            let end = (input.len() - root.rest.len()) as u64;
            match atom.kind {
                b"ftyp" if file_type.replace(atom.body).is_some() => {
                    return exec_err!("duplicate MP4 ftyp box");
                }
                b"moov" if std::mem::replace(&mut seen_movie, true) => {
                    return exec_err!("duplicate MP4 moov box");
                }
                b"moof" => return exec_err!("fragmented MP4 is unsupported"),
                b"mdat" => {
                    let start = end - atom.body.len() as u64;
                    media_data.push(start..end);
                }
                _ => {}
            }
        }
        let file_type = required(file_type)?;
        if file_type.len() < 8
            || !file_type.len().is_multiple_of(4)
            || media_data.is_empty()
        {
            return exec_err!("MP4 requires a valid ftyp and at least one mdat box");
        }
        Ok(Self {
            file_type,
            movie: movie.body,
            media_data,
        })
    }
}

fn read_tracks<'a>(
    movie: &'a [u8],
    movie_scale: u32,
    options: &ClipOptions,
) -> Result<(Track<'a>, Vec<Track<'a>>)> {
    let mut tracks = Boxes::new(Container::Movie, movie);
    let mut video = None;
    let mut audio = Vec::new();
    let mut remaining = options.max_samples;
    while let Some(atom) = tracks.next()? {
        if atom.kind != b"trak" {
            continue;
        }
        let [tkhd, mdia, edits] =
            Boxes::new(Container::Track, atom.body).find([b"tkhd", b"mdia", b"edts"])?;
        let [mdhd, hdlr, minf] = Boxes::new(Container::Media, required(mdia)?)
            .find([b"mdhd", b"hdlr", b"minf"])?;
        let handler = required(hdlr)?;
        if handler.len() < 24 {
            return exec_err!("truncated MP4 hdlr box");
        }
        let handler_type = &handler[8..12];
        let (info_kind, info_min_len, entry_min_len) = match handler_type {
            b"vide" if video.is_none() => (b"vmhd", 12, 78),
            b"soun" if options.keep_audio => (b"smhd", 8, 28),
            _ => continue,
        };
        let [info, dinf, stbl] = Boxes::new(Container::MediaInfo, required(minf)?)
            .find([info_kind, b"dinf", b"stbl"])?;
        let info = required(info)?;
        if info.len() < info_min_len {
            return exec_err!("truncated MP4 media info header");
        }
        let data_info = required(dinf)?;
        let tables =
            SampleTable::read(required(stbl)?, data_info, entry_min_len, &mut remaining)?;
        let media_header = DurationHeader::read(b"mdhd", required(mdhd)?)?;
        let clock = Clock::read(movie_scale, media_header.timescale()?, edits)?;
        let timeline = Timeline::read(
            tables.count,
            tables.decode_times,
            tables.composition_offsets,
        )?;
        let track = Track {
            header: DurationHeader::read(b"tkhd", required(tkhd)?)?,
            media_header,
            handler,
            info: Atom {
                kind: info_kind,
                body: info,
            },
            data_info,
            tables,
            timeline,
            clock,
        };
        if handler_type == b"vide" {
            video = Some(track);
        } else {
            audio.push(track);
        }
    }
    let video =
        video.ok_or_else(|| exec_datafusion_err!("MP4 contains no video track"))?;
    Ok((video, audio))
}

struct SampleTable<'a> {
    descriptions: &'a [u8],
    description_count: usize,
    intra_only: bool,
    count: usize,
    sizes: Sizes<'a>,
    chunks: ChunkOffsets<'a>,
    chunk_layout: &'a [[u8; 12]],
    decode_times: &'a [[u8; 8]],
    composition_offsets: Option<&'a [u8]>,
    sync: Option<&'a [[u8; 4]]>,
}

impl<'a> SampleTable<'a> {
    fn read(
        samples: &'a [u8],
        data_info: &'a [u8],
        entry_min_len: usize,
        remaining: &mut usize,
    ) -> Result<Self> {
        let [
            stsd,
            stsz,
            stz2,
            stco,
            co64,
            stsc,
            stts,
            ctts,
            stss,
            senc,
            saiz,
            saio,
        ] = Boxes::new(Container::Samples, samples).find([
            b"stsd", b"stsz", b"stz2", b"stco", b"co64", b"stsc", b"stts", b"ctts",
            b"stss", b"senc", b"saiz", b"saio",
        ])?;
        if stz2.is_some() {
            return exec_err!("compact MP4 sample sizes (stz2) are unsupported");
        }
        if [senc, saiz, saio].iter().any(Option::is_some) {
            return exec_err!("MP4 auxiliary sample data is unsupported");
        }
        let (count, sizes) = Sizes::read(required(stsz)?)?;
        if count == 0 {
            return exec_err!("MP4 retained tracks must contain samples");
        }
        *remaining = remaining.checked_sub(count).ok_or_else(|| {
            exec_datafusion_err!("MP4 source sample count exceeds max_samples")
        })?;
        let descriptions = required(stsd)?;
        let (description_count, intra_only) =
            read_descriptions(descriptions, data_info, entry_min_len)?;
        let chunks = match (stco, co64) {
            (Some(stco), None) => ChunkOffsets::Short(table(stco)?),
            (None, Some(co64)) => ChunkOffsets::Wide(table(co64)?),
            _ => return exec_err!("MP4 requires exactly one chunk offset table"),
        };
        let chunk_layout = table(required(stsc)?)?;
        let decode_times = table(required(stts)?)?;
        let sync = stss.map(table).transpose()?;
        if let Some(sync) = sync {
            validate_sync_samples(count, sync)?;
        }
        Ok(Self {
            descriptions,
            description_count,
            intra_only,
            count,
            sizes,
            chunks,
            chunk_layout,
            decode_times,
            composition_offsets: ctts,
            sync,
        })
    }
}

fn read_descriptions(
    body: &[u8],
    data_info: &[u8],
    entry_min_len: usize,
) -> Result<(usize, bool)> {
    let [references] = Boxes::new(Container::DataInfo, data_info).find([b"dref"])?;
    let references = full_box(required(references)?)?;
    let reference_count = word(references)? as usize;
    let mut references = &references[4..];
    if !(1..=MAX_BOXES.min(references.len() / 8)).contains(&reference_count) {
        return exec_err!("invalid MP4 data reference count");
    }
    for _ in 0..reference_count {
        let (reference, rest) = Atom::take(references)?;
        if reference.kind != b"url " || reference.body != [0, 0, 0, 1] {
            return exec_err!("external MP4 data references are unsupported");
        }
        references = rest;
    }
    let data = full_box(body)?;
    let count = word(data)? as usize;
    let mut data = &data[4..];
    if !(1..=MAX_BOXES.min(data.len() / 8)).contains(&count) {
        return exec_err!("invalid MP4 sample description count");
    }
    let mut intra_only = true;
    for _ in 0..count {
        let (entry, rest) = Atom::take(data)?;
        if matches!(entry.kind, b"encv" | b"enca") {
            return exec_err!("encrypted MP4 sample entries are unsupported");
        }
        if entry.body.len() < entry_min_len {
            return exec_err!("truncated MP4 sample entry");
        }
        let reference = u16::from_be_bytes([entry.body[6], entry.body[7]]) as usize;
        if !(1..=reference_count).contains(&reference) {
            return exec_err!("invalid MP4 sample entry data reference index");
        }
        intra_only &= matches!(entry.kind, b"mjpg" | b"jpeg" | b"MJPG");
        data = rest;
    }
    if !data.is_empty() || !references.is_empty() {
        return exec_err!(
            "MP4 sample description or data reference count disagrees with its length"
        );
    }
    Ok((count, intra_only))
}

struct Track<'a> {
    header: DurationHeader<'a>,
    media_header: DurationHeader<'a>,
    handler: &'a [u8],
    info: Atom<'a>,
    data_info: &'a [u8],
    tables: SampleTable<'a>,
    timeline: Timeline,
    clock: Clock,
}

struct Window {
    samples: Range<usize>,
    visible: Range<i128>,
}

impl<'a> Track<'a> {
    fn video_window(&self, start_ms: u64, end_ms: u64) -> Result<Window> {
        let clock = &self.clock;
        let visible = self.timeline.visible(clock);
        let requested = clock.window_ms(start_ms, end_ms)?;
        if requested.end > visible.end {
            return exec_err!("MP4 clip end_ms exceeds the video track duration");
        }
        let start = requested.start.max(visible.start);
        let Some(coverage) = self.timeline.coverage(clock, &(start..requested.end))
        else {
            return exec_err!("MP4 clip window contains no video samples");
        };
        let cutoff = start.min(coverage.visible.start.max(visible.start));
        let usable_sync = |i: usize| {
            let position = clock.position(self.timeline.samples[i].presentation());
            let in_leading_gap =
                i == 0 && start == visible.start && position == coverage.visible.start;
            (position <= cutoff || in_leading_gap).then_some((position, i))
        };
        let (position, sync) = match self.tables.sync {
            Some(sync) => sync
                .iter()
                .map(|entry| u32::from_be_bytes(*entry) as usize - 1)
                .take_while(|&i| i <= coverage.samples.start)
                .filter_map(usable_sync)
                .max(),
            None if self.tables.intra_only => (0..=coverage.samples.start)
                .filter_map(usable_sync)
                .max(),
            None if start_ms == 0 => usable_sync(0),
            None => return exec_err!("MP4 requires a sync sample table for nonzero starts on predictive video"),
        }
        .ok_or_else(|| exec_datafusion_err!("MP4 has no sync sample at or before the clip start"))?;
        let visible = position.max(visible.start)..coverage.visible.end.min(visible.end);
        let window = self.timeline.coverage(clock, &visible).ok_or_else(|| {
            exec_datafusion_err!(
                "MP4 sync sample does not cover the requested presentation window"
            )
        })?;
        if window.samples.start < sync {
            return exec_err!("MP4 presentation order crosses the clip's sync boundary");
        }
        Ok(Window {
            samples: sync..window.samples.end,
            visible,
        })
    }

    fn select_audio(
        self,
        video: &Range<i128>,
        video_scale: i128,
        data: &[Range<u64>],
    ) -> Result<Option<SelectedTrack<'a>>> {
        let audio_scale = self.clock.media_scale;
        let start = scaled(video.start, audio_scale)?;
        let end = scaled(video.end, audio_scale)?;
        let source = self.timeline.visible(&self.clock);
        let cut = source.start.max(start.div_euclid(video_scale))
            ..source.end.min(ceil_div(end, video_scale));
        let Some(window) = self.timeline.coverage(&self.clock, &cut) else {
            return Ok(None);
        };
        let visible =
            cut.start.max(window.visible.start)..cut.end.min(window.visible.end);
        let relative = |position| {
            let ticks = scaled(position, video_scale)? - start;
            Ok::<_, datafusion_common::DataFusionError>(
                ceil_div(ticks, video_scale * audio_scale).max(0),
            )
        };
        let lead = relative(visible.start)?;
        let end =
            relative(visible.end)?.min(ceil_div(video.end - video.start, video_scale));
        if end <= lead {
            return Ok(None);
        }
        let window = Window { visible, ..window };
        self.select(window, lead, end - lead, data).map(Some)
    }

    fn select(
        self,
        window: Window,
        lead: i128,
        duration: i128,
        data: &[Range<u64>],
    ) -> Result<SelectedTrack<'a>> {
        let locations = chunk_ranges(
            self.tables.chunk_layout,
            self.tables.chunks,
            self.tables.description_count,
            self.tables.count,
            self.tables.sizes,
            window.samples.clone(),
            Some(data),
        )?;
        let dts = self.timeline.samples[window.samples.start].decode_time;
        // A uniform composition shift is needed only when a signed CTS places
        // the first visible frame before the first retained decode timestamp.
        let origin = self.clock.media_time(window.visible.start) - i128::from(dts);
        let shift = -origin.min(0);
        let movie_duration = u64::try_from(lead + duration)
            .map_err(|_| exec_datafusion_err!("MP4 clip movie duration overflows u64"))?;
        Ok(SelectedTrack {
            track: self,
            samples: window.samples,
            locations,
            media_time: i64::try_from(origin + shift).map_err(|_| {
                exec_datafusion_err!("MP4 clip media origin overflows i64")
            })?,
            shift: shift as i64,
            lead: lead as u64,
            movie_duration,
        })
    }
}

struct SelectedTrack<'a> {
    track: Track<'a>,
    samples: Range<usize>,
    locations: Vec<SampleLocation>,
    media_time: i64,
    shift: i64,
    lead: u64,
    movie_duration: u64,
}

#[cfg(test)]
mod tests;
