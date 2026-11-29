// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use datafusion_common::{Result, ScalarValue, exec_err, internal_err};
use serde::Deserialize;
use serde_json::Value;

use super::clip::{ClipOptions, clip};
use crate::ResolvedMedia;
use crate::llm::transform::{
    MediaTransformOp, OpOptions, ScalarArgument, deserialize_options,
};

const MIME: &str = "video/mp4";

#[derive(Debug, Default)]
pub(crate) struct Mp4Clip(ClipOptions);

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct SqlOptions {
    max_clip_bytes: Option<u64>,
    max_samples: Option<usize>,
    keep_audio: bool,
}

impl MediaTransformOp for Mp4Clip {
    fn name(&self) -> &'static str {
        "mp4_clip"
    }

    fn scalar_arguments(&self) -> &'static [ScalarArgument] {
        &[ScalarArgument::Integer; 2]
    }

    fn null_options_use_default(&self) -> bool {
        true
    }

    fn configure(&self, options: Value) -> Result<Arc<dyn MediaTransformOp>> {
        let options: SqlOptions = deserialize_options(self.name(), options)?;
        let defaults = ClipOptions::default();
        Ok(Arc::new(Self(ClipOptions {
            max_clip_bytes: options.max_clip_bytes.unwrap_or(defaults.max_clip_bytes),
            max_samples: options.max_samples.unwrap_or(defaults.max_samples),
            keep_audio: options.keep_audio,
        })))
    }

    fn output_mime(&self, _inputs: &[ResolvedMedia]) -> &'static str {
        MIME
    }

    fn fixed_output_mime(&self) -> Option<&'static str> {
        Some(MIME)
    }

    fn apply(
        &self,
        inputs: Vec<ResolvedMedia>,
        options: &OpOptions,
    ) -> Result<ResolvedMedia> {
        let (
            [input],
            [
                ScalarValue::Int64(Some(start)),
                ScalarValue::Int64(Some(end)),
            ],
        ) = (inputs.as_slice(), options.arguments.as_slice())
        else {
            return internal_err!(
                "mp4_clip requires one media input and two Int64 times"
            );
        };
        let (Ok(start), Ok(end)) = (u64::try_from(*start), u64::try_from(*end)) else {
            return exec_err!("mp4_clip times must be nonnegative");
        };
        Ok(ResolvedMedia {
            bytes: clip(&input.bytes, start, end, &self.0)?.into(),
            mime: Some(MIME.into()),
            etag: None,
        })
    }
}
