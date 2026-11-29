// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

pub(super) fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_be_bytes()).collect()
}

pub(super) fn atom(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    [(body.len() as u32 + 8).to_be_bytes().as_slice(), kind, body].concat()
}

fn container(kind: &[u8; 4], children: &[Vec<u8>]) -> Vec<u8> {
    atom(kind, &children.concat())
}

fn hex(src: &str) -> Vec<u8> {
    src.as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|chars| u8::from_str_radix(std::str::from_utf8(chars).unwrap(), 16).unwrap())
        .collect()
}

fn duration_box(
    kind: &[u8; 4],
    wide: bool,
    scale: u32,
    duration: u32,
    id: u32,
) -> Vec<u8> {
    let (offset, len) = match kind {
        b"mvhd" => (16, 100),
        b"mdhd" => (16, 24),
        b"tkhd" => (20, 84),
        _ => unreachable!(),
    };
    let (offset, len) = if wide {
        (offset + 8, len + 12)
    } else {
        (offset, len)
    };
    let mut header = vec![0; len];
    header[0] = u8::from(wide);
    if kind == b"tkhd" {
        header[3] = 3;
        header[offset - 8..offset - 4].copy_from_slice(&id.to_be_bytes());
        header[len - 8..len].copy_from_slice(&words(&[16 << 16, 16 << 16]));
        header[len - 44..len - 8].copy_from_slice(&words(&[
            65_536,
            0,
            0,
            0,
            65_536,
            0,
            0,
            0,
            1 << 30,
        ]));
    } else {
        header[offset - 4..offset].copy_from_slice(&scale.to_be_bytes());
        if kind == b"mvhd" {
            let matrix = len - 64;
            header[matrix..matrix + 36].copy_from_slice(&words(&[
                65_536,
                0,
                0,
                0,
                65_536,
                0,
                0,
                0,
                1 << 30,
            ]));
            header[len - 4..].copy_from_slice(&3u32.to_be_bytes());
            let after_duration = offset + if wide { 8 } else { 4 };
            header[after_duration..after_duration + 8]
                .copy_from_slice(&words(&[65_536, 1 << 24]));
        } else {
            header[len - 4..len - 2].copy_from_slice(&0x55c4u16.to_be_bytes());
        }
    }
    let duration = if wide {
        u64::from(duration).to_be_bytes().to_vec()
    } else {
        duration.to_be_bytes().to_vec()
    };
    header[offset..offset + duration.len()].copy_from_slice(&duration);
    atom(kind, &header)
}

pub(super) struct FixtureTrack {
    video: bool,
    pub(super) description: Vec<u8>,
    pub(super) second_description: Option<Vec<u8>>,
    pub(super) samples: Vec<Vec<u8>>,
    scale: u32,
    pub(super) delta: u32,
    pub(super) sync: Option<Vec<u32>>,
    pub(super) ctts: Option<(u8, Vec<i32>)>,
    // Normal-rate edits as (movie duration, signed media time).
    pub(super) edits: Vec<(u32, i32)>,
}

impl FixtureTrack {
    pub(super) fn mjpeg() -> Self {
        let samples = [24, 48, 64, 96, 172, 220]
            .into_iter()
            .map(|luma| {
                let mut bytes = Vec::new();
                jpeg_encoder::Encoder::new(&mut bytes, 80)
                    .encode(&[luma; 16 * 16], 16, 16, jpeg_encoder::ColorType::Luma)
                    .unwrap();
                bytes
            })
            .collect();
        Self {
            video: true,
            description: visual_entry(b"jpeg", &[]),
            second_description: None,
            samples,
            scale: 90_000,
            delta: 90_000,
            sync: None,
            ctts: None,
            edits: Vec::new(),
        }
    }

    pub(super) fn h264(signed: bool) -> Self {
        // Two three-frame closed GOPs with one B-frame each. Only the SPS/PPS
        // and length-prefixed access units are fixture data; all boxes are built here.
        let config = hex(
            "0164000affe100176764000aacd95ec044000003000400000300083c48965801000668ebe3cb22c0",
        );
        let samples = [
            "000000166588840017fffeee82be0536cd103f072c2acbc9f9c1",
            "00000008419a226c415ffef0",
            "00000008019e4179057f9281",
            "000000166588820005fffeee82be0536cd103f072c2acbc9f9c0",
            "00000008419a226c415ffef1",
            "00000008019e4179057f9281",
        ]
        .map(hex)
        .to_vec();
        Self {
            video: true,
            description: visual_entry(b"avc1", &atom(b"avcC", &config)),
            second_description: None,
            samples,
            scale: 1000,
            delta: 1000,
            sync: Some(vec![1, 4]),
            ctts: Some(if signed {
                (1, vec![0, 1000, -1000, 0, 1000, -1000])
            } else {
                (0, vec![2000, 3000, 1000, 2000, 3000, 1000])
            }),
            edits: if signed { vec![] } else { vec![(6000, 2000)] },
        }
    }

    pub(super) fn audio() -> Self {
        let mut entry = vec![0; 28];
        entry[7] = 1;
        entry[16..20].copy_from_slice(&words(&[0x0001_0010]));
        entry[24..28].copy_from_slice(&words(&[8_000 << 16]));
        Self {
            video: false,
            description: atom(b"mp4a", &entry),
            second_description: None,
            samples: (0..10).map(|i| vec![i; 4]).collect(),
            scale: 8_000,
            delta: 4_000,
            sync: None,
            ctts: None,
            edits: vec![(1350, -1), (5000, 0)],
        }
    }

    fn boxes(&self, data_start: usize, wide: bool, id: u32) -> Vec<u8> {
        let count = self.samples.len() as u32;
        let descriptions = 1 + u32::from(self.second_description.is_some());
        let mut stsd = words(&[0, descriptions]);
        stsd.extend_from_slice(&self.description);
        if let Some(second) = &self.second_description {
            stsd.extend_from_slice(second);
        }
        let stsz = atom(
            b"stsz",
            &words(
                &[0, 0, count]
                    .into_iter()
                    .chain(self.samples.iter().map(|s| s.len() as u32))
                    .collect::<Vec<_>>(),
            ),
        );
        let mut offsets = words(&[0, count]);
        let mut next = data_start;
        for sample in &self.samples {
            if wide {
                offsets.extend_from_slice(&(next as u64).to_be_bytes());
            } else {
                offsets.extend_from_slice(&(next as u32).to_be_bytes());
            }
            next += sample.len();
        }
        let mut stbl = vec![
            atom(b"stsd", &stsd),
            atom(b"stts", &words(&[0, 1, count, self.delta])),
            atom(b"stsc", &words(&[0, 2, 1, 1, 1, 3, 1, descriptions])),
            stsz,
            atom(if wide { b"co64" } else { b"stco" }, &offsets),
        ];
        if let Some(sync) = &self.sync {
            stbl.push(atom(
                b"stss",
                &words(&[&[0, sync.len() as u32], sync.as_slice()].concat()),
            ));
        }
        if let Some((version, offsets)) = &self.ctts {
            let mut body = words(&[u32::from(*version) << 24, offsets.len() as u32]);
            for &offset in offsets {
                body.extend_from_slice(&words(&[1, offset.cast_unsigned()]));
            }
            stbl.push(atom(b"ctts", &body));
        }

        let handler = if self.video { b"vide" } else { b"soun" };
        let hdlr = atom(b"hdlr", &[&[0; 8][..], handler, &[0; 13]].concat());
        let dinf = container(
            b"dinf",
            &[atom(
                b"dref",
                &[words(&[0, 1]), atom(b"url ", &[0, 0, 0, 1])].concat(),
            )],
        );
        let info = if self.video {
            atom(b"vmhd", &words(&[1, 0, 0]))
        } else {
            atom(b"smhd", &words(&[0, 0]))
        };
        let media_duration = count * self.delta;
        let movie_duration = if self.edits.is_empty() {
            media_duration * 1000 / self.scale
        } else {
            self.edits.iter().map(|&(duration, _)| duration).sum()
        };

        let mut track = vec![duration_box(b"tkhd", wide, 0, movie_duration, id)];
        if !self.edits.is_empty() {
            let mut elst = words(&[0, self.edits.len() as u32]);
            for &(duration, start) in &self.edits {
                elst.extend_from_slice(&words(&[
                    duration,
                    start.cast_unsigned(),
                    65_536,
                ]));
            }
            track.push(container(b"edts", &[atom(b"elst", &elst)]));
        }
        track.push(container(
            b"mdia",
            &[
                duration_box(b"mdhd", wide, self.scale, media_duration, 0),
                hdlr,
                container(b"minf", &[info, dinf, container(b"stbl", &stbl)]),
            ],
        ));
        container(b"trak", &track)
    }
}

pub(super) fn visual_entry(kind: &[u8; 4], config: &[u8]) -> Vec<u8> {
    let mut entry = vec![0; 78];
    entry[7] = 1; // Self-contained dref.
    entry[24..36].copy_from_slice(&words(&[0x0010_0010, 72 << 16, 72 << 16]));
    entry[41] = 1;
    entry[74..78].copy_from_slice(&words(&[0x0018_ffff]));
    entry.extend_from_slice(config);
    atom(kind, &entry)
}

pub(super) fn fixture(tracks: &[&FixtureTrack], tail: bool, padding: &[u8]) -> Vec<u8> {
    let ftyp = atom(b"ftyp", b"isom\0\0\x02\0isomiso2avc1mp41");
    let payload = tracks
        .iter()
        .flat_map(|track| &track.samples)
        .flatten()
        .copied()
        .chain(padding.iter().copied())
        .collect::<Vec<_>>();
    let mdat = atom(b"mdat", &payload);
    let moov = |mut offset| {
        let mut children = vec![duration_box(b"mvhd", tail, 1000, 6000, 0)];
        for (i, track) in tracks.iter().enumerate() {
            children.push(track.boxes(offset, tail, i as u32 + 1));
            offset += track.samples.iter().map(Vec::len).sum::<usize>();
        }
        container(b"moov", &children)
    };
    if tail {
        let moov = moov(ftyp.len() + 8);
        [ftyp, mdat, moov].concat()
    } else {
        let moov = moov(ftyp.len() + moov(0).len() + 8);
        [ftyp, moov, mdat].concat()
    }
}
