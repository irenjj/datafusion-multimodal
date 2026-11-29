// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

mod manifest;
mod read;
mod write;

use crate::sink::{attempt_path as artifact_path, checksum};

pub use manifest::{
    ShuffleManifest, ShuffleManifestRef, ShufflePartitionRange, ShufflePartitionSlice,
    ShufflePartitioning, ShuffleSegment, ShuffleSplitCheckpoint, ShuffleStageCoordinator,
};
pub use read::{
    BroadcastReadCodec, BroadcastStageExec, ShufflePartitionExec, ShuffleReadCodec,
    ShuffleStageReader,
};
pub(crate) use read::{leaf_properties, no_children};
pub use write::{ConsolidatedShuffleSink, ShuffleCompression, ShuffleWriteOptions};

pub(crate) const MANIFEST_NAME: &str = "SHUFFLE_MANIFEST.json";
const IPC_END: [u8; 8] = [0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0];
const MAX_SINGLE_PUT_BYTES: u64 = 5 * 1024 * 1024 * 1024;
const MAX_SEGMENTS: usize = u16::MAX as usize + 1;
const SHUFFLE_FILE: &str = "shuffle.arrow";

fn attempt_path(split_id: u64, attempt_id: u32) -> String {
    artifact_path(split_id, attempt_id, SHUFFLE_FILE)
}

fn segment_path(split_id: u64, attempt_id: u32, index: usize) -> String {
    artifact_path(split_id, attempt_id, &format!("shuffle-{index:04x}.arrow"))
}

pub(crate) fn is_shuffle_file(file: &str) -> bool {
    file == SHUFFLE_FILE
        || file
            .strip_prefix("shuffle-")
            .and_then(|index| index.strip_suffix(".arrow"))
            .is_some_and(|index| {
                index.len() == 4
                    && index
                        .bytes()
                        .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
            })
}
