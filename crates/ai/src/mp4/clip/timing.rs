// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::ops::Range;

use datafusion_common::{Result, exec_datafusion_err, exec_err};

use super::Window;
use crate::mp4::{Boxes, Container, entries, required, word};

pub(super) fn scaled(value: i128, factor: i128) -> Result<i128> {
    value
        .checked_mul(factor)
        .ok_or_else(|| exec_datafusion_err!("MP4 clip time conversion overflows"))
}

pub(super) fn ceil_div(value: i128, divisor: i128) -> i128 {
    value.div_euclid(divisor) + i128::from(value.rem_euclid(divisor) != 0)
}

/// Positions in the original movie timeline, in units of 1 / (movie_scale * media_scale).
pub(super) struct Clock {
    movie_scale: i128,
    pub(super) media_scale: i128,
    lead: i128,
    media_start: i128,
    edit_end: Option<i128>,
}

impl Clock {
    pub(super) fn read(
        movie_scale: u32,
        media_scale: u32,
        edits: Option<&[u8]>,
    ) -> Result<Self> {
        let (lead, media_start, duration) = edits
            .map(read_edits)
            .transpose()?
            .map_or((0, 0, None), |(lead, start, duration)| {
                (lead, start, Some(duration))
            });
        let media_scale = i128::from(media_scale);
        let lead = i128::from(lead) * media_scale;
        Ok(Self {
            movie_scale: i128::from(movie_scale),
            media_scale,
            lead,
            media_start: i128::from(media_start),
            edit_end: duration.map(|duration| lead + i128::from(duration) * media_scale),
        })
    }

    pub(super) fn position(&self, media_time: i128) -> i128 {
        self.lead + (media_time - self.media_start) * self.movie_scale
    }

    pub(super) fn media_time(&self, position: i128) -> i128 {
        self.media_start + (position - self.lead).div_euclid(self.movie_scale)
    }

    pub(super) fn window_ms(&self, start: u64, end: u64) -> Result<Range<i128>> {
        let factor = self.movie_scale * self.media_scale;
        // With integer sample timestamps, rounding the boundaries out includes
        // exactly the samples that intersect the half-open requested interval.
        Ok(scaled(i128::from(start), factor)? / 1000
            ..ceil_div(scaled(i128::from(end), factor)?, 1000))
    }
}

fn read_edits(edits: &[u8]) -> Result<(u64, i64, u64)> {
    let [elst] = Boxes::new(Container::Edit, edits).find([b"elst"])?;
    let Some(([version, 0, 0, 0], body)) = required(elst)?.split_first_chunk::<4>()
    else {
        return exec_err!("invalid MP4 elst header");
    };
    let count = word(body)? as usize;
    if !(1..=2).contains(&count) {
        return exec_err!(
            "MP4 clip supports one media edit and an optional leading empty edit"
        );
    }
    let body = &body[4..];
    let edits = match version {
        0 => entries::<12>(count, body)?
            .iter()
            .map(|row| {
                let ([duration, media_time, rate], _) = row.as_chunks::<4>() else {
                    unreachable!("version 0 edit has three 32-bit fields")
                };
                (
                    u64::from(u32::from_be_bytes(*duration)),
                    i64::from(i32::from_be_bytes(*media_time)),
                    *rate,
                )
            })
            .collect::<Vec<_>>(),
        1 => entries::<20>(count, body)?
            .iter()
            .map(|row| {
                let (fields, rate) = row
                    .split_last_chunk::<4>()
                    .expect("version 1 edit has a rate");
                let ([duration, media_time], _) = fields.as_chunks::<8>() else {
                    unreachable!("version 1 edit has two 64-bit fields")
                };
                (
                    u64::from_be_bytes(*duration),
                    i64::from_be_bytes(*media_time),
                    *rate,
                )
            })
            .collect(),
        _ => return exec_err!("unsupported MP4 elst version"),
    };
    let (lead, (duration, media_time, rate)) = match edits.as_slice() {
        [media] => (0, *media),
        [(lead, -1, [0, 1, 0, 0]), media] => (*lead, *media),
        _ => {
            return exec_err!(
                "MP4 clip supports only one media edit after an optional empty edit"
            );
        }
    };
    if media_time < 0 || duration == 0 || rate != [0, 1, 0, 0] {
        return exec_err!(
            "MP4 clip requires a nonempty media edit at normal playback rate"
        );
    }
    Ok((lead, media_time, duration))
}

pub(super) struct Timing {
    pub(super) decode_time: u64,
    pub(super) duration: u32,
    pub(super) offset: i64,
    end: i128,
}

impl Timing {
    pub(super) fn presentation(&self) -> i128 {
        i128::from(self.decode_time) + i128::from(self.offset)
    }
}

pub(super) struct Timeline {
    pub(super) samples: Vec<Timing>,
    pub(super) decode_end: u64,
    pub(super) composition_version: Option<u8>,
    presentation_end: i128,
}

impl Timeline {
    pub(super) fn read(
        count: usize,
        decode_times: &[[u8; 8]],
        composition_offsets: Option<&[u8]>,
    ) -> Result<Self> {
        let mut samples = Vec::with_capacity(count);
        let mut decode_end = 0;
        for run in decode_times {
            let (length, delta) = run.split_first_chunk::<4>().expect("stts row");
            let length = u32::from_be_bytes(*length) as usize;
            let duration = word(delta)?;
            if length == 0 || duration == 0 || length > count - samples.len() {
                return exec_err!("invalid MP4 decode time run");
            }
            for _ in 0..length {
                let decode_time = decode_end;
                decode_end += u64::from(duration);
                samples.push(Timing {
                    decode_time,
                    duration,
                    offset: 0,
                    end: i128::from(decode_end),
                });
            }
        }
        if samples.len() != count {
            return exec_err!(
                "MP4 decode time table does not cover the declared samples"
            );
        }
        let composition_version = composition_offsets
            .map(|body| apply_composition_offsets(&mut samples, body))
            .transpose()?;
        if composition_version.is_some() {
            set_presentation_ends(&mut samples);
        }
        let presentation_end = samples.iter().map(|sample| sample.end).max().unwrap_or(0);
        Ok(Self {
            samples,
            decode_end,
            composition_version,
            presentation_end,
        })
    }

    pub(super) fn visible(&self, clock: &Clock) -> Range<i128> {
        let end = clock.position(self.presentation_end);
        clock.lead..clock.edit_end.map_or(end, |edit_end| edit_end.min(end))
    }

    /// Find the decode interval containing every sample presented in the window.
    pub(super) fn coverage(&self, clock: &Clock, window: &Range<i128>) -> Option<Window> {
        if window.is_empty() {
            return None;
        }
        let mut first = None;
        let mut last = 0;
        let mut earliest = i128::MAX;
        let mut latest = i128::MIN;
        for (i, sample) in self.samples.iter().enumerate() {
            let start = clock.position(sample.presentation());
            let end = clock.position(sample.end);
            if start < window.end && end > window.start {
                first.get_or_insert(i);
                last = i + 1;
                earliest = earliest.min(start);
                latest = latest.max(end);
            }
        }
        Some(Window {
            samples: first?..last,
            visible: earliest..latest,
        })
    }
}

fn apply_composition_offsets(samples: &mut [Timing], body: &[u8]) -> Result<u8> {
    let Some(([version @ (0 | 1), 0, 0, 0], body)) = body.split_first_chunk::<4>() else {
        return exec_err!("invalid MP4 ctts version or flags");
    };
    let count = word(body)? as usize;
    let mut rest = samples;
    for run in entries::<8>(count, &body[4..])? {
        let (length, offset) = run.split_first_chunk::<4>().expect("ctts row");
        let length = u32::from_be_bytes(*length) as usize;
        let offset = word(offset)?;
        let offset = if *version == 0 {
            i64::from(offset)
        } else {
            i64::from(offset.cast_signed())
        };
        let Some((run, remaining)) =
            rest.split_at_mut_checked(length).filter(|_| length != 0)
        else {
            return exec_err!("invalid MP4 composition offset run");
        };
        for timing in run {
            timing.offset = offset;
        }
        rest = remaining;
    }
    if !rest.is_empty() {
        return exec_err!(
            "MP4 composition offset table does not cover the declared samples"
        );
    }
    Ok(*version)
}

fn set_presentation_ends(samples: &mut [Timing]) {
    // Composition order can differ from decode order. In a variable-rate
    // stream the next distinct PTS determines when a presentation ends.
    let mut order = (0..samples.len()).collect::<Vec<_>>();
    order.sort_unstable_by_key(|&i| samples[i].presentation());
    let mut previous = None;
    let mut next = None;
    for i in order.into_iter().rev() {
        let timing = &mut samples[i];
        let start = timing.presentation();
        if previous != Some(start) {
            next = previous;
            previous = Some(start);
        }
        timing.end = next.unwrap_or_else(|| start + i128::from(timing.duration));
    }
}
