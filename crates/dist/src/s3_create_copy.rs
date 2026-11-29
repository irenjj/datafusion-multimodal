// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::ffi::OsStr;
use std::fmt;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;

use datafusion::common::{Result, plan_datafusion_err};
use futures::{TryStreamExt, future::BoxFuture, stream::BoxStream};
use object_store::aws::{AmazonS3Builder, AmazonS3ConfigKey};
use object_store::path::Path;
use object_store::{
    CopyMode, CopyOptions, Error as StoreError, Extensions, GetOptions, GetResult,
    ListResult, MultipartUpload, ObjectMeta, ObjectStore, ObjectStoreExt, PutMode,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions,
    RenameTargetMode, Result as StoreResult,
};
use prost::bytes::Bytes;

const MAX_BYTES_ENV: &str = "DF_DIST_S3_CREATE_COPY_MAX_BYTES";
const DEFAULT_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Build the S3 store used by `dist-worker`.
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub fn build_dist_s3_store(builder: AmazonS3Builder) -> Result<Arc<dyn ObjectStore>> {
    let max_bytes = copy_limit(std::env::var_os(MAX_BYTES_ENV).as_deref())?;
    let native_copy = builder
        .get_config_value(&AmazonS3ConfigKey::CopyIfNotExists)
        .is_some();
    let bucket = builder
        .get_config_value(&AmazonS3ConfigKey::Bucket)
        .unwrap_or_default();
    let inner: Arc<dyn ObjectStore> = Arc::new(builder.build().map_err(|_| {
        plan_datafusion_err!(
            "Cannot configure S3 object store for s3://{bucket}. Check the AWS connection settings and AWS_COPY_IF_NOT_EXISTS"
        )
    })?);
    if native_copy {
        return Ok(inner);
    }
    // Multipart copy requires the gateway to enforce If-None-Match on completion,
    // which not all S3-compatible gateways do. Dist commits already rely on PutMode::Create.
    Ok(Arc::new(CreateCopyStore { inner, max_bytes }))
}

fn copy_limit(value: Option<&OsStr>) -> Result<usize> {
    let Some(value) = value else {
        return Ok(DEFAULT_MAX_BYTES);
    };
    value
        .to_str()
        .filter(|value| value.bytes().all(|byte| byte.is_ascii_digit()))
        .and_then(|value| value.parse::<NonZeroUsize>().ok())
        .map(NonZeroUsize::get)
        .ok_or_else(|| {
            plan_datafusion_err!(
                "{MAX_BYTES_ENV} must be a positive integer number of bytes"
            )
        })
}

#[derive(Debug)]
pub(crate) enum CreateCopyError {
    Limit { size: u64, limit: usize },
    SizeMismatch { expected: u64, read: u64 },
}

impl fmt::Display for CreateCopyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Limit { size, limit } => write!(
                f,
                "S3 create-only copy source is {size} bytes, above the {limit}-byte limit. Set {MAX_BYTES_ENV} to a larger positive integer to raise the limit"
            ),
            Self::SizeMismatch { expected, read } => write!(
                f,
                "S3 create-only copy read {read} bytes but HEAD reported {expected} bytes"
            ),
        }
    }
}

impl std::error::Error for CreateCopyError {}

impl From<CreateCopyError> for StoreError {
    fn from(error: CreateCopyError) -> Self {
        Self::Generic {
            store: "S3",
            source: Box::new(error),
        }
    }
}

#[derive(Debug)]
struct CreateCopyStore {
    inner: Arc<dyn ObjectStore>,
    max_bytes: usize,
}

impl fmt::Display for CreateCopyStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.inner, f)
    }
}

impl CreateCopyStore {
    #[expect(
        clippy::result_large_err,
        reason = "preserve object_store errors in the ObjectStore interface"
    )]
    async fn copy_create(
        &self,
        from: &Path,
        to: &Path,
        extensions: Extensions,
    ) -> StoreResult<()> {
        let expected = self
            .inner
            .get_opts(
                from,
                GetOptions {
                    head: true,
                    extensions: extensions.clone(),
                    ..Default::default()
                },
            )
            .await?
            .meta
            .size;
        if expected > self.max_bytes as u64 {
            return Err(CreateCopyError::Limit {
                size: expected,
                limit: self.max_bytes,
            }
            .into());
        }
        // The staging key is immutable. Reading a specific version would require
        // s3:GetObjectVersion in addition to the permissions for the current key.
        let mut object = self
            .inner
            .get_opts(
                from,
                GetOptions {
                    extensions: extensions.clone(),
                    ..Default::default()
                },
            )
            .await?;
        let attributes = std::mem::take(&mut object.attributes);
        let payload = read_payload(object.into_stream(), expected).await?;
        let options = PutOptions {
            mode: PutMode::Create,
            attributes,
            extensions,
            ..Default::default()
        };
        match self.inner.put_opts(to, payload, options).await {
            Ok(_) => Ok(()),
            Err(error @ StoreError::Precondition { .. }) => {
                Err(StoreError::AlreadyExists {
                    path: to.to_string(),
                    source: Box::new(error),
                })
            }
            Err(error) => Err(error),
        }
    }
}

#[expect(
    clippy::result_large_err,
    reason = "preserve object_store errors from the GET stream"
)]
async fn read_payload(
    mut stream: BoxStream<'static, StoreResult<Bytes>>,
    expected: u64,
) -> StoreResult<PutPayload> {
    let mut chunks = Vec::new();
    let mut read = 0u64;
    while let Some(chunk) = stream.try_next().await? {
        read = read.saturating_add(chunk.len() as u64);
        if read > expected {
            return Err(CreateCopyError::SizeMismatch { expected, read }.into());
        }
        if !chunk.is_empty() {
            chunks.push(chunk);
        }
    }
    if read != expected {
        return Err(CreateCopyError::SizeMismatch { expected, read }.into());
    }
    Ok(chunks.into_iter().collect())
}

// The boxed futures implement the trait's async signatures without an extra dependency.
#[deny(clippy::missing_trait_methods)]
impl ObjectStore for CreateCopyStore {
    fn put_opts<'s, 'p, 'f>(
        &'s self,
        location: &'p Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> BoxFuture<'f, StoreResult<PutResult>>
    where
        's: 'f,
        'p: 'f,
        Self: 'f,
    {
        self.inner.put_opts(location, payload, opts)
    }

    fn put_multipart_opts<'s, 'p, 'f>(
        &'s self,
        location: &'p Path,
        opts: PutMultipartOptions,
    ) -> BoxFuture<'f, StoreResult<Box<dyn MultipartUpload>>>
    where
        's: 'f,
        'p: 'f,
        Self: 'f,
    {
        self.inner.put_multipart_opts(location, opts)
    }

    fn get_opts<'s, 'p, 'f>(
        &'s self,
        location: &'p Path,
        opts: GetOptions,
    ) -> BoxFuture<'f, StoreResult<GetResult>>
    where
        's: 'f,
        'p: 'f,
        Self: 'f,
    {
        self.inner.get_opts(location, opts)
    }

    fn get_ranges<'s, 'p, 'r, 'f>(
        &'s self,
        location: &'p Path,
        ranges: &'r [Range<u64>],
    ) -> BoxFuture<'f, StoreResult<Vec<Bytes>>>
    where
        's: 'f,
        'p: 'f,
        'r: 'f,
        Self: 'f,
    {
        self.inner.get_ranges(location, ranges)
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, StoreResult<Path>>,
    ) -> BoxStream<'static, StoreResult<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, StoreResult<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, StoreResult<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    fn list_with_delimiter<'s, 'p, 'f>(
        &'s self,
        prefix: Option<&'p Path>,
    ) -> BoxFuture<'f, StoreResult<ListResult>>
    where
        's: 'f,
        'p: 'f,
        Self: 'f,
    {
        self.inner.list_with_delimiter(prefix)
    }

    fn copy_opts<'s, 'p, 't, 'f>(
        &'s self,
        from: &'p Path,
        to: &'t Path,
        options: CopyOptions,
    ) -> BoxFuture<'f, StoreResult<()>>
    where
        's: 'f,
        'p: 'f,
        't: 'f,
        Self: 'f,
    {
        match options.mode {
            CopyMode::Create => Box::pin(self.copy_create(from, to, options.extensions)),
            CopyMode::Overwrite => self.inner.copy_opts(from, to, options),
        }
    }

    fn rename_opts<'s, 'p, 't, 'f>(
        &'s self,
        from: &'p Path,
        to: &'t Path,
        options: RenameOptions,
    ) -> BoxFuture<'f, StoreResult<()>>
    where
        's: 'f,
        'p: 'f,
        't: 'f,
        Self: 'f,
    {
        match options.target_mode {
            RenameTargetMode::Overwrite => self.inner.rename_opts(from, to, options),
            RenameTargetMode::Create => Box::pin(async move {
                self.copy_create(from, to, options.extensions).await?;
                self.inner.delete(from).await
            }),
        }
    }
}

#[cfg(test)]
mod tests;
