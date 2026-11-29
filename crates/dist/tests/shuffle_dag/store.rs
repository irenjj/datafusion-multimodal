// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::fmt::{self, Display, Formatter};
use std::sync::atomic::{AtomicUsize, Ordering};

use futures::future::BoxFuture;
use futures::stream::BoxStream;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore, PutMode, PutMultipartOptions, PutOptions, PutPayload, PutResult, Result,
    memory::InMemory, path::Path,
};

#[derive(Debug, Default)]
pub(super) struct CountingStore {
    inner: InMemory,
    pub(super) puts: AtomicUsize,
    pub(super) ranges: AtomicUsize,
    pub(super) peak_ranges: AtomicUsize,
    active: AtomicUsize,
}

impl Display for CountingStore {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str("CountingStore")
    }
}

impl ObjectStore for CountingStore {
    fn put_opts<'s, 'p, 'f>(
        &'s self,
        path: &'p Path,
        data: PutPayload,
        options: PutOptions,
    ) -> BoxFuture<'f, Result<PutResult>>
    where
        's: 'f,
        'p: 'f,
        Self: 'f,
    {
        self.puts.fetch_add(1, Ordering::Relaxed);
        assert_eq!(options.mode, PutMode::Create);
        self.inner.put_opts(path, data, options)
    }

    fn put_multipart_opts<'s, 'p, 'f>(
        &'s self,
        _: &'p Path,
        _: PutMultipartOptions,
    ) -> BoxFuture<'f, Result<Box<dyn MultipartUpload>>>
    where
        's: 'f,
        'p: 'f,
        Self: 'f,
    {
        panic!("shuffle must use one conditional PUT");
    }

    fn get_opts<'s, 'p, 'f>(
        &'s self,
        path: &'p Path,
        options: GetOptions,
    ) -> BoxFuture<'f, Result<GetResult>>
    where
        's: 'f,
        'p: 'f,
        Self: 'f,
    {
        Box::pin(async move {
            if options.range.is_none() {
                return self.inner.get_opts(path, options).await;
            }
            self.ranges.fetch_add(1, Ordering::Relaxed);
            let active = self.active.fetch_add(1, Ordering::Relaxed) + 1;
            self.peak_ranges.fetch_max(active, Ordering::Relaxed);
            // Let other in-flight requests reach this counter without using a timer.
            tokio::task::yield_now().await;
            let result = self.inner.get_opts(path, options).await;
            self.active.fetch_sub(1, Ordering::Relaxed);
            result
        })
    }

    fn delete_stream(
        &self,
        paths: BoxStream<'static, Result<Path>>,
    ) -> BoxStream<'static, Result<Path>> {
        self.inner.delete_stream(paths)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_delimiter<'s, 'p, 'f>(
        &'s self,
        prefix: Option<&'p Path>,
    ) -> BoxFuture<'f, Result<ListResult>>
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
    ) -> BoxFuture<'f, Result<()>>
    where
        's: 'f,
        'p: 'f,
        't: 'f,
        Self: 'f,
    {
        self.inner.copy_opts(from, to, options)
    }
}
