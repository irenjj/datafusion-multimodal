// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex};

use futures::{future::BoxFuture, stream::BoxStream};
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore, PutMultipartOptions, PutOptions, PutPayload, PutResult, Result,
};

#[derive(Debug)]
pub(super) struct StageReads {
    inner: Arc<dyn ObjectStore>,
    gets: Mutex<BTreeMap<Path, usize>>,
}

impl StageReads {
    pub(super) fn new(inner: Arc<dyn ObjectStore>) -> Self {
        Self {
            inner,
            gets: Mutex::default(),
        }
    }

    pub(super) fn take_gets(&self) -> BTreeMap<Path, usize> {
        std::mem::take(&mut *self.gets.lock().unwrap())
    }
}

impl fmt::Display for StageReads {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("stage GET recorder")
    }
}

impl ObjectStore for StageReads {
    fn get_opts<'s, 'p, 'f>(
        &'s self,
        path: &'p Path,
        opts: GetOptions,
    ) -> BoxFuture<'f, Result<GetResult>>
    where
        's: 'f,
        'p: 'f,
        Self: 'f,
    {
        Box::pin(async move {
            if !opts.head && path.filename() == Some("data.parquet") {
                *self.gets.lock().unwrap().entry(path.clone()).or_default() += 1;
            }
            self.inner.get_opts(path, opts).await
        })
    }

    fn put_opts<'s, 'p, 'f>(
        &'s self,
        path: &'p Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> BoxFuture<'f, Result<PutResult>>
    where
        's: 'f,
        'p: 'f,
        Self: 'f,
    {
        self.inner.put_opts(path, payload, opts)
    }

    fn put_multipart_opts<'s, 'p, 'f>(
        &'s self,
        path: &'p Path,
        opts: PutMultipartOptions,
    ) -> BoxFuture<'f, Result<Box<dyn MultipartUpload>>>
    where
        's: 'f,
        'p: 'f,
        Self: 'f,
    {
        self.inner.put_multipart_opts(path, opts)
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

    fn delete_stream(
        &self,
        paths: BoxStream<'static, Result<Path>>,
    ) -> BoxStream<'static, Result<Path>> {
        self.inner.delete_stream(paths)
    }

    fn copy_opts<'s, 'p, 't, 'f>(
        &'s self,
        from: &'p Path,
        to: &'t Path,
        opts: CopyOptions,
    ) -> BoxFuture<'f, Result<()>>
    where
        's: 'f,
        'p: 'f,
        't: 'f,
        Self: 'f,
    {
        self.inner.copy_opts(from, to, opts)
    }
}
