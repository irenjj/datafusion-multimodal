// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

#![cfg(feature = "runtime")]

use std::fmt;
use std::ops::Range;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use bytes::Bytes;
use datafusion_ai::{MediaRef, MediaResolver, ObjectStoreMediaResolver};
use datafusion_common::Result;
use datafusion_execution::runtime_env::RuntimeEnv;
use futures::stream::BoxStream;
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetRange, GetResult, ListResult, MultipartUpload,
    ObjectMeta, ObjectStore, ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload,
    PutResult,
};

#[derive(Debug, Default)]
struct CountingStore {
    store: InMemory,
    reads: Mutex<Vec<Option<Range<u64>>>>,
    // Pretend the store cannot serve a particular merged range correctly.
    malformed_range: Option<Range<u64>>,
}

impl fmt::Display for CountingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("CountingStore")
    }
}

#[async_trait]
impl ObjectStore for CountingStore {
    async fn get_opts(
        &self,
        path: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        let range = match options.range.as_ref() {
            Some(GetRange::Bounded(range)) => Some(range.clone()),
            None if options.head => None,
            _ => panic!("expected a bounded GET or HEAD"),
        };
        self.reads.lock().unwrap().push(range.clone());
        let mut result = self.store.get_opts(path, options).await?;
        if range.is_some() && range == self.malformed_range {
            result.range.end -= 1;
        }
        Ok(result)
    }

    async fn put_opts(
        &self,
        path: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.store.put_opts(path, payload, options).await
    }

    async fn put_multipart_opts(
        &self,
        path: &Path,
        options: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.store.put_multipart_opts(path, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.store.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&Path>,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.store.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&Path>,
    ) -> object_store::Result<ListResult> {
        self.store.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.store.copy_opts(from, to, options).await
    }
}

fn reference(start: u64, end: u64) -> MediaRef {
    MediaRef {
        uri: "memory://batch/asset".into(),
        byte_offset: Some(start),
        byte_len: Some(end - start),
        etag: None,
        mime: Some("application/test".into()),
    }
}

async fn setup(
    data: Bytes,
    malformed_range: Option<Range<u64>>,
) -> Result<(ObjectStoreMediaResolver, Arc<CountingStore>, Option<String>)> {
    let store = Arc::new(CountingStore {
        malformed_range,
        ..Default::default()
    });
    let etag = store.put(&Path::from("asset"), data.into()).await?.e_tag;
    let runtime = RuntimeEnv::default();
    runtime.register_object_store(&"memory://batch".parse().unwrap(), store.clone());
    Ok((
        ObjectStoreMediaResolver::new(runtime.object_store_registry),
        store,
        etag,
    ))
}

#[tokio::test]
async fn eight_consecutive_ranges_use_one_get_and_share_the_buffer() -> Result<()> {
    let payload = Bytes::from_static(b"0123456789abcdefghijklmnopqrstuv");
    let (resolver, store, etag) = setup(payload.clone(), None).await?;
    let refs: Vec<_> = (0..8)
        .rev()
        .map(|i| {
            let mut media = reference(i * 4, (i + 1) * 4);
            media.etag = etag.clone();
            media
        })
        .collect();
    let output = resolver.resolve_batch(&refs, Some(4)).await?;
    assert_eq!(*store.reads.lock().unwrap(), [Some(0..32)]);
    assert_eq!(output.len(), 8);
    let base = output[7].bytes.as_ptr().addr();
    for (i, item) in output.iter().rev().enumerate() {
        assert_eq!(item.bytes, payload.slice(i * 4..(i + 1) * 4));
        assert_eq!(item.bytes.as_ptr().addr(), base + i * 4);
        assert_eq!(item.mime.as_deref(), Some("application/test"));
        assert_eq!(item.etag, etag);
    }
    Ok(())
}

#[tokio::test]
async fn coalescing_respects_gap_and_span_with_unsorted_overlapping_ranges() -> Result<()>
{
    let data = Bytes::from_static(b"0123456789abcdefghijklmnopqrstuv");
    let (resolver, store, _) = setup(data.clone(), None).await?;
    let resolver = resolver.with_coalesce_limits(2, 8);
    let spans = [20..22, 4..6, 3..5, 0..2, 8..10, 17..19, 7..7];
    let refs = spans
        .iter()
        .map(|r| reference(r.start as u64, r.end as u64))
        .collect::<Vec<_>>();
    let output = resolver.resolve_batch(&refs, None).await?;
    assert_eq!(
        *store.reads.lock().unwrap(),
        [Some(0..6), Some(8..10), Some(17..22)]
    );
    for (item, span) in output.iter().zip(spans) {
        assert_eq!(item.bytes, data.slice(span));
    }
    assert!(output.last().unwrap().etag.is_none());
    Ok(())
}

#[tokio::test]
async fn malformed_merged_get_falls_back_and_validates_each_range() -> Result<()> {
    let (resolver, store, etag) =
        setup(Bytes::from_static(b"abcdefghi"), Some(1..5)).await?;
    let refs = [
        reference(3, 5),
        reference(1, 3),
        MediaRef {
            etag: etag.clone(),
            ..reference(u64::MAX, u64::MAX)
        },
    ];
    let output = resolver.resolve_batch(&refs, Some(2)).await?;
    assert_eq!(
        *store.reads.lock().unwrap(),
        [Some(1..5), None, Some(3..5), None, Some(1..3), None]
    );
    assert_eq!(output[0].bytes, "de");
    assert_eq!(output[1].bytes, "bc");
    assert!(output[2].bytes.is_empty());
    assert_eq!(output[2].etag, etag);
    let mismatched = MediaRef {
        etag: Some("stale".into()),
        ..reference(2, 4)
    };
    for (refs, limit, message) in [
        (vec![reference(1, 2), mismatched], Some(2), "ETag mismatch"),
        (
            vec![reference(1, 2), reference(2, 5)],
            Some(2),
            "exceeds max_bytes",
        ),
        (
            vec![reference(1, 2), reference(6, 12)],
            Some(6),
            "outside the object length",
        ),
    ] {
        let error = resolver
            .resolve_batch(&refs, limit)
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains(message), "{error}");
    }
    Ok(())
}

#[tokio::test]
async fn batch_separates_paths_and_store_instances() -> Result<()> {
    let first = Arc::new(InMemory::new());
    let second = Arc::new(InMemory::new());
    for (store, name, value) in [
        (&first, "asset", "aa"),
        (&first, "different", "bb"),
        (&second, "asset", "cc"),
    ] {
        store
            .put(
                &Path::from(name),
                Bytes::from_static(value.as_bytes()).into(),
            )
            .await?;
    }
    let runtime = RuntimeEnv::default();
    runtime.register_object_store(&"memory://batch".parse().unwrap(), first.clone());
    runtime.register_object_store(&"memory://alias".parse().unwrap(), first);
    runtime.register_object_store(&"memory://other".parse().unwrap(), second);
    let resolver = ObjectStoreMediaResolver::new(runtime.object_store_registry);
    let refs = [
        reference(0, 1),
        MediaRef {
            uri: "memory://batch/different".into(),
            ..reference(0, 1)
        },
        MediaRef {
            uri: "memory://other/asset".into(),
            ..reference(0, 1)
        },
        MediaRef {
            uri: "memory://alias/asset".into(),
            ..reference(1, 2)
        },
    ];
    let items = resolver.resolve_batch(&refs, None).await?;
    let data = &items[0].bytes;
    assert_eq!(items[3].bytes.as_ptr().addr(), data.as_ptr().addr() + 1);
    for (item, expected) in items.iter().zip(["a", "b", "c", "a"]) {
        assert_eq!(item.bytes, expected);
    }
    Ok(())
}
