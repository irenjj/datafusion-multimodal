// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

mod manifest;
mod read;
mod write;

use sha2::{Digest, Sha256};

pub use manifest::{
    ShuffleManifest, ShuffleManifestRef, ShufflePartitionRange, ShufflePartitioning,
    ShuffleSplitCheckpoint, ShuffleStageCoordinator,
};
pub use read::{
    BroadcastReadCodec, BroadcastStageExec, ShufflePartitionExec, ShuffleReadCodec,
    ShuffleStageReader,
};
pub(crate) use read::{leaf_properties, no_children};
pub use write::{ConsolidatedShuffleSink, ShuffleCompression, ShuffleWriteOptions};

const MANIFEST_NAME: &str = "SHUFFLE_MANIFEST.json";
const IPC_END: [u8; 8] = [0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0];
const MAX_SINGLE_PUT_BYTES: u64 = 5 * 1024 * 1024 * 1024;

fn checksum(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn attempt_path(split_id: u64, attempt_id: u32) -> String {
    format!("attempts/split-{split_id:016x}-attempt-{attempt_id:04x}/shuffle.arrow")
}
