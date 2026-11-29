// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use datafusion_common::{Result, exec_datafusion_err, exec_err};

use super::SelectedTrack;
use super::timing::Timing;
use crate::mp4::{BoxType, SampleLocation, word};

struct Writer {
    bytes: Vec<u8>,
    limit: usize,
    chunk_patches: Vec<(usize, u32)>,
    payload_offset: u32,
}

impl Writer {
    fn append(&mut self, bytes: &[u8]) -> Result<()> {
        let end = self
            .bytes
            .len()
            .checked_add(bytes.len())
            .filter(|&end| end <= self.limit)
            .ok_or_else(|| {
                exec_datafusion_err!("MP4 output exceeds max_clip_bytes {}", self.limit)
            })?;
        if end > self.bytes.capacity() {
            let capacity = end
                .max(self.bytes.capacity().saturating_mul(2))
                .min(self.limit);
            self.bytes
                .try_reserve_exact(capacity - self.bytes.len())
                .map_err(|_| exec_datafusion_err!("could not allocate MP4 output"))?;
        }
        self.bytes.extend_from_slice(bytes);
        Ok(())
    }

    fn word(&mut self, value: u32) -> Result<()> {
        self.append(&value.to_be_bytes())
    }

    fn atom(
        &mut self,
        kind: &BoxType,
        write: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        let start = self.bytes.len();
        self.word(0)?;
        self.append(kind)?;
        write(self)?;
        let len = (self.bytes.len() - start) as u32;
        self.bytes[start..start + 4].copy_from_slice(&len.to_be_bytes());
        Ok(())
    }

    fn table(
        &mut self,
        kind: &BoxType,
        version: u8,
        write: impl FnOnce(&mut Self) -> Result<usize>,
    ) -> Result<()> {
        self.atom(kind, |out| {
            out.append(&[version, 0, 0, 0])?;
            let offset = out.bytes.len();
            out.word(0)?;
            let count = write(out)? as u32;
            out.bytes[offset..offset + 4].copy_from_slice(&count.to_be_bytes());
            Ok(())
        })
    }
}

pub(super) struct DurationHeader<'a> {
    kind: &'static BoxType,
    body: &'a [u8],
    offset: usize,
    width: usize,
}

impl<'a> DurationHeader<'a> {
    pub(super) fn read(kind: &'static BoxType, body: &'a [u8]) -> Result<Self> {
        let (offset, min_len) = match kind {
            b"mvhd" => (16, 100),
            b"mdhd" => (16, 24),
            b"tkhd" => (20, 84),
            _ => return exec_err!("invalid MP4 duration box type"),
        };
        let (offset, width, min_len) = match body.first() {
            Some(0) => (offset, 4, min_len),
            Some(1) => (offset + 8, 8, min_len + 12),
            _ => return exec_err!("unsupported MP4 duration box version"),
        };
        if body.len() < min_len {
            return exec_err!("truncated MP4 duration box");
        }
        Ok(Self {
            kind,
            body,
            offset,
            width,
        })
    }

    pub(super) fn timescale(&self) -> Result<u32> {
        let scale = word(&self.body[self.offset - 4..])?;
        if scale == 0 {
            return exec_err!("MP4 timescale must be positive");
        }
        Ok(scale)
    }

    fn write(&self, out: &mut Writer, duration: u64) -> Result<()> {
        let duration = duration.to_be_bytes();
        let prefix = 8 - self.width;
        if duration[..prefix].iter().any(|&byte| byte != 0) {
            return exec_err!(
                "rebuilt MP4 duration does not fit in its source header version"
            );
        }
        out.atom(self.kind, |out| {
            out.append(&self.body[..self.offset])?;
            out.append(&duration[prefix..])?;
            out.append(&self.body[self.offset + self.width..])
        })
    }
}

pub(super) fn remux(
    input: &[u8],
    file_type: &[u8],
    movie: &DurationHeader<'_>,
    tracks: &[SelectedTrack<'_>],
    limit: usize,
) -> Result<Vec<u8>> {
    let mut output = Writer {
        bytes: Vec::new(),
        limit,
        chunk_patches: Vec::new(),
        payload_offset: 0,
    };
    let payload_len: u64 = tracks
        .iter()
        .flat_map(|track| &track.locations)
        .map(|sample| sample.range.end - sample.range.start)
        .try_fold(0u64, |sum, len| {
            sum.checked_add(len).filter(|&sum| sum <= limit as u64)
        })
        .ok_or_else(|| {
            exec_datafusion_err!("MP4 payload exceeds max_clip_bytes {limit}")
        })?;
    if payload_len == 0 {
        return exec_err!("MP4 clip has no media payload");
    }
    output.atom(b"ftyp", |out| out.append(file_type))?;
    output.atom(b"moov", |out| {
        movie.write(out, tracks[0].movie_duration)?;
        for track in tracks {
            write_track(out, track)?;
        }
        Ok(())
    })?;
    // The output is capped well below 4 GiB, so all rebuilt offsets fit stco.
    let payload_start = (output.bytes.len() + 8) as u32;
    for &(position, relative) in &output.chunk_patches {
        output.bytes[position..position + 4]
            .copy_from_slice(&(payload_start + relative).to_be_bytes());
    }
    output.atom(b"mdat", |out| {
        for location in tracks.iter().flat_map(|track| &track.locations) {
            let bytes = input
                .get(location.range.start as usize..location.range.end as usize)
                .ok_or_else(|| {
                    exec_datafusion_err!("MP4 sample bytes are outside the input")
                })?;
            out.append(bytes)?;
        }
        Ok(())
    })?;
    Ok(output.bytes)
}

fn write_track(out: &mut Writer, selected: &SelectedTrack<'_>) -> Result<()> {
    let track = &selected.track;
    let times = &track.timeline.samples[selected.samples.clone()];
    out.atom(b"trak", |out| {
        track.header.write(out, selected.movie_duration)?;
        write_edit(out, selected)?;
        out.atom(b"mdia", |out| {
            let decode_end = track
                .timeline
                .samples
                .get(selected.samples.end)
                .map_or(track.timeline.decode_end, |sample| sample.decode_time);
            track
                .media_header
                .write(out, decode_end - times[0].decode_time)?;
            out.atom(b"hdlr", |out| out.append(track.handler))?;
            out.atom(b"minf", |out| {
                out.atom(track.info.kind, |out| out.append(track.info.body))?;
                out.atom(b"dinf", |out| out.append(track.data_info))?;
                out.atom(b"stbl", |out| write_sample_table(out, selected, times))
            })
        })
    })
}

fn write_edit(out: &mut Writer, track: &SelectedTrack<'_>) -> Result<()> {
    // A media edit preserves the selected presentation window when decode-only
    // samples precede or follow it, and aligns whole, unmodified audio packets.
    out.atom(b"edts", |out| {
        out.table(b"elst", 1, |out| {
            if track.lead != 0 {
                out.append(&track.lead.to_be_bytes())?;
                out.append(&(-1i64).to_be_bytes())?;
                out.word(0x0001_0000)?;
            }
            out.append(&(track.movie_duration - track.lead).to_be_bytes())?;
            out.append(&track.media_time.to_be_bytes())?;
            out.word(0x0001_0000)?;
            Ok(1 + usize::from(track.lead != 0))
        })
    })
}

fn write_sample_table(
    out: &mut Writer,
    selected: &SelectedTrack<'_>,
    times: &[Timing],
) -> Result<()> {
    let tables = &selected.track.tables;
    let locations = &selected.locations;
    out.atom(b"stsd", |out| out.append(tables.descriptions))?;
    out.table(b"stts", 0, |out| {
        write_runs(out, times, |sample| Ok(sample.duration))
    })?;
    if selected.track.timeline.composition_version.is_some() || selected.shift != 0 {
        write_composition_offsets(out, selected, times)?;
    }
    out.table(b"stsc", 0, |out| {
        let mut count = 0;
        for chunk in output_chunks(locations) {
            count += 1;
            out.word(count as u32)?;
            out.word(chunk.len() as u32)?;
            out.word(chunk[0].description)?;
        }
        Ok(count)
    })?;
    out.atom(b"stsz", |out| {
        out.word(0)?; // Version and flags.
        out.word(0)?; // Sizes are stored per sample.
        out.word(locations.len() as u32)?;
        for sample in locations {
            out.word(sample_len(sample))?;
        }
        Ok(())
    })?;
    out.table(b"stco", 0, |out| {
        let mut count = 0;
        for chunk in output_chunks(locations) {
            out.chunk_patches
                .push((out.bytes.len(), out.payload_offset));
            out.word(0)?;
            out.payload_offset += chunk.iter().map(sample_len).sum::<u32>();
            count += 1;
        }
        Ok(count)
    })?;
    if let Some(sync) = tables.sync {
        out.table(b"stss", 0, |out| {
            let mut count = 0;
            for row in sync {
                let sample = u32::from_be_bytes(*row) as usize - 1;
                if selected.samples.contains(&sample) {
                    out.word((sample - selected.samples.start + 1) as u32)?;
                    count += 1;
                }
            }
            Ok(count)
        })?;
    }
    Ok(())
}

fn output_chunks(
    locations: &[SampleLocation],
) -> impl Iterator<Item = &[SampleLocation]> {
    locations.chunk_by(|a, b| a.description == b.description)
}

fn sample_len(sample: &SampleLocation) -> u32 {
    (sample.range.end - sample.range.start) as u32
}

fn write_composition_offsets(
    out: &mut Writer,
    selected: &SelectedTrack<'_>,
    times: &[Timing],
) -> Result<()> {
    let shift = selected.shift;
    let version = if shift == 0 {
        selected.track.timeline.composition_version.unwrap_or(0)
    } else {
        u8::from(times.iter().any(|sample| sample.offset + shift < 0))
    };
    out.table(b"ctts", version, |out| {
        write_runs(out, times, |sample| {
            let offset = sample.offset + shift;
            let encoded = if version == 0 {
                u32::try_from(offset)
            } else {
                i32::try_from(offset).map(i32::cast_unsigned)
            };
            encoded.map_err(|_| {
                exec_datafusion_err!("rebuilt MP4 composition offset is out of range")
            })
        })
    })
}

fn write_runs(
    out: &mut Writer,
    times: &[Timing],
    value: impl Fn(&Timing) -> Result<u32>,
) -> Result<usize> {
    let mut count = 0;
    let mut rows = times.iter();
    if let Some(first) = rows.next() {
        let mut current = value(first)?;
        let mut length = 1;
        for sample in rows {
            let next = value(sample)?;
            if next == current {
                length += 1;
            } else {
                out.word(length)?;
                out.word(current)?;
                count += 1;
                length = 1;
                current = next;
            }
        }
        out.word(length)?;
        out.word(current)?;
        count += 1;
    }
    Ok(count)
}
