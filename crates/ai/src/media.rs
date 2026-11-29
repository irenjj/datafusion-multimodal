// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::{fmt::Debug, ops::Range};

use async_trait::async_trait;
use bytes::Bytes;
use datafusion_common::{Result, plan_datafusion_err, plan_err};

use crate::MediaRef;

/// Resolved byte range semantics derived from a validated [`MediaRef`].
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MediaByteRange {
    /// Read the entire object (`byte_offset: None, byte_len: None`).
    Full,
    /// Read from `offset` to EOF (`byte_offset: Some(offset), byte_len: None`).
    FromOffset(u64),
    /// Read the half-open range `[start, end)`, with `start == end` for zero length.
    Bounded(Range<u64>),
}

impl MediaRef {
    /// Validate the URI, byte range, and optional MIME type.
    ///
    /// # Errors
    /// Returns a planning error for a blank URI, a blank MIME type, or
    /// a bounded range whose end exceeds `u64::MAX`.
    ///
    /// # Public Only for Internal Use:
    ///
    /// This is not a public API and is for internal use only; see [API policy] for details.
    /// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
    #[doc(hidden)]
    pub fn validate(&self) -> Result<()> {
        if self.uri.trim().is_empty() {
            return plan_err!("df.media_ref URI must not be blank");
        }
        if let Some(len) = self.byte_len {
            checked_range_end(self.byte_offset.unwrap_or(0), len)?;
        }
        if self
            .mime
            .as_ref()
            .is_some_and(|mime| mime.trim().is_empty())
        {
            return plan_err!("df.media_ref MIME type must not be blank");
        }
        Ok(())
    }

    /// Validate this reference and resolve its byte range.
    ///
    /// # Errors
    /// Returns the planning errors of [`MediaRef::validate`].
    ///
    /// # Public Only for Internal Use:
    ///
    /// This is not a public API and is for internal use only; see [API policy] for details.
    /// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
    #[doc(hidden)]
    pub fn byte_range(&self) -> Result<MediaByteRange> {
        self.validate()?;
        match (self.byte_offset, self.byte_len) {
            (None, None) => Ok(MediaByteRange::Full),
            (Some(offset), None) => Ok(MediaByteRange::FromOffset(offset)),
            (offset, Some(len)) => {
                let start = offset.unwrap_or(0);
                let end = checked_range_end(start, len)?;
                Ok(MediaByteRange::Bounded(start..end))
            }
        }
    }
}

fn checked_range_end(start: u64, len: u64) -> Result<u64> {
    start.checked_add(len).ok_or_else(|| {
        plan_datafusion_err!(
            "df.media_ref byte range overflows u64 (offset {start}, length {len})"
        )
    })
}

/// Bytes and metadata obtained by resolving a [`MediaRef`].
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedMedia {
    /// Resolved raw bytes, limited by the requested `max_bytes`.
    pub bytes: Bytes,
    /// Observed or declared MIME type, if known.
    pub mime: Option<String>,
    /// Observed opaque ETag from the backing store, if available.
    pub etag: Option<String>,
}

/// Asynchronously resolve a [`MediaRef`] to bytes.
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
#[async_trait]
pub trait MediaResolver: Debug + Send + Sync {
    /// Resolve `media` into raw bytes.
    ///
    /// Implementations must:
    ///
    /// 1. Validate `media` via [`MediaRef::validate`].
    /// 2. Enforce `max_bytes`, when set, without allocating unbounded memory.
    /// 3. Compare a supplied `media.etag` by opaque equality when the backing
    ///    store supports ETag verification.
    /// 4. Support `byte_len == Some(0)` without failing on empty slices.
    ///
    /// # Errors
    /// Returns an error for invalid references, read failures, ETag mismatches
    /// when verification is supported, or payloads larger than `max_bytes`.
    async fn resolve(
        &self,
        media: &MediaRef,
        max_bytes: Option<u64>,
    ) -> Result<ResolvedMedia>;

    /// Resolve references in input order, applying `max_bytes` to each result.
    /// The default delegates to [`Self::resolve`] one reference at a time.
    async fn resolve_batch(
        &self,
        refs: &[MediaRef],
        max_bytes: Option<u64>,
    ) -> Result<Vec<ResolvedMedia>> {
        let mut output = Vec::with_capacity(refs.len());
        for media in refs {
            output.push(self.resolve(media, max_bytes).await?);
        }
        Ok(output)
    }

    /// Whether a successful bounded read returns exactly the declared byte length.
    /// Operators use this guarantee to reserve a row's byte budget before
    /// batching reads. Resolvers without it receive the remaining budget one
    /// reference at a time.
    #[doc(hidden)]
    fn exact_bounded_reads(&self) -> bool {
        false
    }
}

#[cfg(feature = "runtime")]
mod object_store_resolver {
    use std::collections::HashMap;
    use std::fmt;
    use std::sync::Arc;

    use bytes::BytesMut;
    use datafusion_common::{DataFusionError, exec_datafusion_err, exec_err};
    use datafusion_execution::object_store::ObjectStoreRegistry;
    use futures::TryStreamExt;
    use object_store::path::Path;
    use object_store::{Attribute, GetOptions, GetRange, ObjectStore, ObjectStoreExt};
    use url::{Position, Url};

    use super::*;
    use crate::sanitize::sanitized_detail;

    /// Resolves references with a DataFusion runtime's object store registry.
    ///
    /// # Public Only for Internal Use:
    /// This is not a public API and is for internal use only; see [API policy] for details.
    /// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
    #[doc(hidden)]
    #[derive(Debug)]
    pub struct ObjectStoreMediaResolver {
        stores: Arc<dyn ObjectStoreRegistry>,
        max_coalesce_gap_bytes: u64,
        max_coalesce_span_bytes: u64,
    }

    impl ObjectStoreMediaResolver {
        /// Use the same object stores as the session that reads the media references.
        ///
        /// ```
        /// use std::sync::Arc;
        /// use datafusion_ai::ObjectStoreMediaResolver;
        /// use datafusion_execution::{config::SessionConfig, runtime_env::RuntimeEnv};
        ///
        /// let env = RuntimeEnv::default();
        /// let resolver = ObjectStoreMediaResolver::new(Arc::clone(&env.object_store_registry));
        /// let config = SessionConfig::new().with_extension(Arc::new(resolver));
        /// ```
        pub fn new(stores: Arc<dyn ObjectStoreRegistry>) -> Self {
            Self {
                stores,
                max_coalesce_gap_bytes: 1 << 20,
                max_coalesce_span_bytes: 16 << 20,
            }
        }

        /// Set the maximum gap and total span of a batched GET, in bytes.
        /// A zero span disables batching. Each returned slice is still limited
        /// by the per-reference `max_bytes` passed to `resolve_batch`.
        #[must_use]
        pub fn with_coalesce_limits(
            mut self,
            max_gap_bytes: u64,
            max_span_bytes: u64,
        ) -> Self {
            self.max_coalesce_gap_bytes = max_gap_bytes;
            self.max_coalesce_span_bytes = max_span_bytes;
            self
        }

        fn location(&self, uri: &Url) -> Result<(Arc<dyn ObjectStore>, Path)> {
            let store = self.stores.get_store(uri).map_err(|error| {
                let message = sanitized_detail(&error.strip_backtrace())
                    .unwrap_or_else(|| "could not resolve the media object store".into());
                if is_transient_media_error(&error) {
                    DataFusionError::External(Box::new(TransientMediaError(message)))
                } else {
                    exec_datafusion_err!("{message}")
                }
            })?;
            let path = Path::from_url_path(uri.path())
                .map_err(|_| exec_datafusion_err!("invalid media object path"))?;
            Ok((store, path))
        }

        async fn resolve_at(
            media: &MediaRef,
            range: MediaByteRange,
            max_bytes: Option<u64>,
            store: &dyn ObjectStore,
            path: &Path,
        ) -> Result<ResolvedMedia> {
            let meta = store
                .head(path)
                .await
                .map_err(|error| store_error(&error))?;
            check_etag(media.etag.as_deref(), meta.e_tag.as_deref())?;
            let range = match range {
                MediaByteRange::Bounded(range) if range.is_empty() => 0..0,
                MediaByteRange::Bounded(range) => range,
                MediaByteRange::Full => 0..meta.size,
                MediaByteRange::FromOffset(start) => start..meta.size,
            };
            if range.start > range.end || range.end > meta.size {
                return exec_err!(
                    "media range is outside the object length of {} bytes",
                    meta.size
                );
            }
            let len = range.end - range.start;
            if let Some(max) = max_bytes
                && len > max
            {
                return exec_err!("media range of {len} bytes exceeds max_bytes {max}");
            }
            if len == 0 {
                return Ok(ResolvedMedia {
                    bytes: Bytes::new(),
                    mime: media.mime.clone(),
                    etag: meta.e_tag,
                });
            }
            let mut resolved =
                read_range(store, path, range, meta.e_tag, meta.version).await?;
            resolved.mime = resolved.mime.or_else(|| media.mime.clone());
            Ok(resolved)
        }

        async fn resolve_group(
            &self,
            path: &Path,
            mut group: RangeGroup,
            refs: &[MediaRef],
            results: &mut [Option<ResolvedMedia>],
        ) {
            group
                .ranges
                .sort_unstable_by_key(|request| request.range.start);
            let mut pending = group.ranges.as_slice();
            while let Some((first, remaining)) = pending.split_first() {
                let mut span = first.range.clone();
                let mut count = 1;
                let mut gap_bytes = 0;
                for next in remaining {
                    let end = span.end.max(next.range.end);
                    let gap = next.range.start.saturating_sub(span.end);
                    if gap > self.max_coalesce_gap_bytes
                        || end - span.start > self.max_coalesce_span_bytes
                    {
                        break;
                    }
                    gap_bytes += gap;
                    span.end = end;
                    count += 1;
                }
                // The bounded GET supplies both bytes and the observed ETag from
                // the same object version. A separate HEAD is unnecessary here.
                if let Ok(media) =
                    read_range(group.store.as_ref(), path, span.clone(), None, None).await
                {
                    for request in &pending[..count] {
                        let reference = &refs[request.index];
                        if check_etag(reference.etag.as_deref(), media.etag.as_deref())
                            .is_ok()
                        {
                            let start = (request.range.start - span.start) as usize;
                            let end = (request.range.end - span.start) as usize;
                            // Sparse spans would otherwise keep far more bytes
                            // alive than the returned media account for.
                            let bytes = if gap_bytes > (span.end - span.start) / 2 {
                                Bytes::copy_from_slice(&media.bytes[start..end])
                            } else {
                                media.bytes.slice(start..end)
                            };
                            results[request.index] = Some(ResolvedMedia {
                                bytes,
                                mime: media
                                    .mime
                                    .clone()
                                    .or_else(|| reference.mime.clone()),
                                etag: media.etag.clone(),
                            });
                        }
                    }
                }
                // Failed spans and mismatches are retried through resolve in
                // input order, along with references that could not be batched.
                pending = &pending[count..];
            }
        }
    }

    struct RangeRequest {
        index: usize,
        range: Range<u64>,
    }

    struct RangeGroup {
        store: Arc<dyn ObjectStore>,
        ranges: Vec<RangeRequest>,
        same_store: bool,
    }

    #[async_trait]
    impl MediaResolver for ObjectStoreMediaResolver {
        fn exact_bounded_reads(&self) -> bool {
            true
        }

        async fn resolve(
            &self,
            media: &MediaRef,
            max_bytes: Option<u64>,
        ) -> Result<ResolvedMedia> {
            let range = media.byte_range()?;
            let uri = parse_uri(media)?;
            if media.byte_len == Some(0) && media.etag.is_none() {
                return Ok(ResolvedMedia {
                    bytes: Bytes::new(),
                    mime: media.mime.clone(),
                    etag: None,
                });
            }
            if max_bytes.is_none() && !matches!(range, MediaByteRange::Bounded(_)) {
                return exec_err!("unbounded media reads require max_bytes");
            }
            let (store, path) = self.location(&uri)?;
            Self::resolve_at(media, range, max_bytes, store.as_ref(), &path).await
        }

        async fn resolve_batch(
            &self,
            refs: &[MediaRef],
            max_bytes: Option<u64>,
        ) -> Result<Vec<ResolvedMedia>> {
            let mut groups = HashMap::<Path, HashMap<String, RangeGroup>>::new();
            let mut locations = vec![None; refs.len()];
            let limit = max_bytes
                .unwrap_or(u64::MAX)
                .min(self.max_coalesce_span_bytes);
            for (index, media) in refs.iter().enumerate() {
                if let Ok(MediaByteRange::Bounded(range)) = media.byte_range()
                    && !range.is_empty()
                    && range.end - range.start <= limit
                    && let Ok(uri) = parse_uri(media)
                    && let Ok((store, path)) = self.location(&uri)
                {
                    let route = &uri[..Position::BeforePath];
                    let group = groups
                        .entry(path.clone())
                        .or_default()
                        .entry(route.to_owned())
                        .or_insert_with(|| RangeGroup {
                            store: Arc::clone(&store),
                            ranges: Vec::new(),
                            same_store: true,
                        });
                    // Custom registries may route by path or return different
                    // instances across lookups. Keep each original binding for fallback.
                    group.same_store &= Arc::ptr_eq(&group.store, &store);
                    group.ranges.push(RangeRequest { index, range });
                    locations[index] = Some((store, path));
                }
            }
            let mut results = vec![None; refs.len()];
            for (path, routes) in groups {
                let mut aliases: Vec<RangeGroup> = Vec::new();
                for group in routes.into_values().filter(|group| group.same_store) {
                    // Explicit registry aliases can share a GET when their
                    // lookups prove they use the same store for this path.
                    if let Some(alias) = aliases
                        .iter_mut()
                        .find(|alias| Arc::ptr_eq(&alias.store, &group.store))
                    {
                        alias.ranges.extend(group.ranges);
                    } else {
                        aliases.push(group);
                    }
                }
                for group in aliases {
                    self.resolve_group(&path, group, refs, &mut results).await;
                }
            }
            let mut output = Vec::with_capacity(refs.len());
            for ((media, result), location) in refs.iter().zip(results).zip(locations) {
                output.push(match (result, location) {
                    (Some(result), _) => result,
                    (None, Some((store, path))) => {
                        Self::resolve_at(
                            media,
                            media.byte_range()?,
                            max_bytes,
                            store.as_ref(),
                            &path,
                        )
                        .await?
                    }
                    (None, None) => self.resolve(media, max_bytes).await?,
                });
            }
            Ok(output)
        }
    }

    fn parse_uri(media: &MediaRef) -> Result<Url> {
        let uri = Url::parse(&media.uri)
            .map_err(|_| exec_datafusion_err!("invalid object store media URI"))?;
        if uri.cannot_be_a_base()
            || !uri.username().is_empty()
            || uri.password().is_some()
            || uri.query().is_some()
            || uri.fragment().is_some()
        {
            return exec_err!("invalid object store media URI");
        }
        Ok(uri)
    }

    async fn read_range(
        store: &dyn ObjectStore,
        path: &Path,
        range: Range<u64>,
        etag: Option<String>,
        version: Option<String>,
    ) -> Result<ResolvedMedia> {
        let len = usize::try_from(range.end - range.start)
            .map_err(|_| exec_datafusion_err!("media range does not fit in memory"))?;
        let response = store
            .get_opts(
                path,
                GetOptions {
                    range: Some(GetRange::Bounded(range.clone())),
                    if_match: etag.clone(),
                    version,
                    ..Default::default()
                },
            )
            .await
            .map_err(|error| store_error(&error))?;
        let observed = response.meta.e_tag.clone();
        check_etag(etag.as_deref(), observed.as_deref())?;
        if response.range != range || range.end > response.meta.size {
            return exec_err!("media store returned an unexpected byte range");
        }
        let mime = response
            .attributes
            .get(&Attribute::ContentType)
            .map(|mime| mime.as_ref().to_owned());
        let bytes = response
            .into_stream()
            .map_err(|error| store_error(&error))
            .try_fold(BytesMut::new(), |mut bytes, chunk| async move {
                if chunk.len() > len - bytes.len() {
                    return exec_err!("media store exceeded the requested {len} bytes");
                }
                bytes.extend_from_slice(&chunk);
                Ok(bytes)
            })
            .await?;
        if bytes.len() != len {
            return exec_err!(
                "media store returned {} bytes, expected {len}",
                bytes.len()
            );
        }
        Ok(ResolvedMedia {
            bytes: bytes.freeze(),
            mime,
            etag: observed,
        })
    }

    fn check_etag(expected: Option<&str>, observed: Option<&str>) -> Result<()> {
        if expected.is_some() && expected != observed {
            return exec_err!("media ETag mismatch");
        }
        Ok(())
    }

    #[derive(Debug)]
    struct TransientMediaError(String);

    impl fmt::Display for TransientMediaError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.0)
        }
    }

    impl std::error::Error for TransientMediaError {}

    fn transient_store_error(error: &object_store::Error) -> bool {
        matches!(
            error,
            object_store::Error::Generic { .. } | object_store::Error::JoinError { .. }
        )
    }

    pub(in crate::media) fn is_transient_media_error(error: &DataFusionError) -> bool {
        match error.find_root() {
            DataFusionError::ObjectStore(error) => transient_store_error(error),
            DataFusionError::External(error) => {
                error.is::<TransientMediaError>()
                    || error
                        .downcast_ref::<object_store::Error>()
                        .is_some_and(transient_store_error)
            }
            DataFusionError::IoError(error) => matches!(
                error.kind(),
                std::io::ErrorKind::TimedOut
                    | std::io::ErrorKind::Interrupted
                    | std::io::ErrorKind::WouldBlock
                    | std::io::ErrorKind::ConnectionAborted
                    | std::io::ErrorKind::ConnectionReset
                    | std::io::ErrorKind::ConnectionRefused
            ),
            _ => false,
        }
    }

    fn store_error(error: &object_store::Error) -> DataFusionError {
        let fallback = match error {
            object_store::Error::NotFound { .. } => "media object not found",
            object_store::Error::Precondition { .. } => "media ETag precondition failed",
            _ => "media object store read failed",
        };
        let message =
            sanitized_detail(&error.to_string()).unwrap_or_else(|| fallback.into());
        if transient_store_error(error) {
            DataFusionError::External(Box::new(TransientMediaError(message)))
        } else {
            exec_datafusion_err!("{message}")
        }
    }
}

#[cfg(feature = "runtime")]
pub use object_store_resolver::ObjectStoreMediaResolver;
#[cfg(feature = "runtime")]
pub(super) fn is_transient_media_error(
    error: &datafusion_common::DataFusionError,
) -> bool {
    object_store_resolver::is_transient_media_error(error)
}
