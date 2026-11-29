// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use futures::{StreamExt, stream};
use object_store::memory::InMemory;
use object_store::{Attribute, Attributes};

use super::*;

fn memory_copy_store(max_bytes: usize) -> CreateCopyStore {
    CreateCopyStore {
        inner: Arc::new(InMemory::new()),
        max_bytes,
    }
}

#[tokio::test]
async fn create_copy_preserves_content_and_does_not_replace_existing_object() -> Result<()>
{
    let store = memory_copy_store(5);
    let from = Path::from("staged");
    let to = Path::from("published");
    let mut attributes = Attributes::new();
    attributes.insert(Attribute::ContentType, "application/octet-stream".into());
    store
        .put_opts(&from, "first".into(), attributes.clone().into())
        .await?;
    store.copy_if_not_exists(&from, &to).await?;
    let copy = store.get(&to).await?;
    assert_eq!(copy.attributes, attributes);
    assert_eq!(copy.bytes().await?.as_ref(), b"first");

    store.put(&from, "other".into()).await?;
    assert!(matches!(
        store.copy_if_not_exists(&from, &to).await,
        Err(StoreError::AlreadyExists { .. })
    ));
    assert_eq!(store.get(&to).await?.bytes().await?.as_ref(), b"first");
    Ok(())
}

#[tokio::test]
async fn create_copy_rejects_oversize_source_without_creating_destination() -> Result<()>
{
    let store = memory_copy_store(4);
    let from = Path::from("staged");
    let to = Path::from("published");
    store.put(&from, "first".into()).await?;
    let message = store
        .copy_if_not_exists(&from, &to)
        .await
        .unwrap_err()
        .to_string();
    assert!(message.contains("above the 4-byte limit"), "{message}");
    assert!(message.contains(MAX_BYTES_ENV), "{message}");
    assert!(matches!(
        store.head(&to).await,
        Err(StoreError::NotFound { .. })
    ));
    Ok(())
}

#[tokio::test]
async fn payload_requires_exactly_the_head_size() {
    for head_size in [3, 5] {
        let chunks =
            stream::iter([Ok(Bytes::from_static(b"12")), Ok(Bytes::from_static(b"34"))]);
        let message = read_payload(chunks.boxed(), head_size)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            message
                .contains(&format!("read 4 bytes but HEAD reported {head_size} bytes")),
            "{message}"
        );
    }
}

#[tokio::test]
async fn overwrite_copy_and_rename_forward_without_create_copy_limit() -> Result<()> {
    let store = memory_copy_store(1);
    let from = Path::from("staged");
    let to = Path::from("published");
    store.put(&from, "first".into()).await?;
    store.put(&to, "old".into()).await?;
    store.copy(&from, &to).await?;
    assert_eq!(store.get(&from).await?.bytes().await?.as_ref(), b"first");
    assert_eq!(store.get(&to).await?.bytes().await?.as_ref(), b"first");

    store.put(&from, "last".into()).await?;
    store.rename(&from, &to).await?;
    assert!(matches!(
        store.head(&from).await,
        Err(StoreError::NotFound { .. })
    ));
    assert_eq!(store.get(&to).await?.bytes().await?.as_ref(), b"last");
    Ok(())
}

#[tokio::test]
async fn create_rename_deletes_source_only_after_successful_publication() -> Result<()> {
    let store = memory_copy_store(5);
    let from = Path::from("staged");
    let to = Path::from("published");
    store.put(&from, "first".into()).await?;
    store.put(&to, "old".into()).await?;
    assert!(matches!(
        store.rename_if_not_exists(&from, &to).await,
        Err(StoreError::AlreadyExists { .. })
    ));
    assert_eq!(store.get(&from).await?.bytes().await?.as_ref(), b"first");
    assert_eq!(store.get(&to).await?.bytes().await?.as_ref(), b"old");

    store.delete(&to).await?;
    store.rename_if_not_exists(&from, &to).await?;
    assert!(matches!(
        store.head(&from).await,
        Err(StoreError::NotFound { .. })
    ));
    assert_eq!(store.get(&to).await?.bytes().await?.as_ref(), b"first");
    Ok(())
}

#[test]
fn create_copy_limit_requires_positive_decimal_bytes() {
    assert_eq!(copy_limit(None).unwrap(), 64 * 1024 * 1024);
    assert_eq!(copy_limit(Some(OsStr::new("2048"))).unwrap(), 2048);
    for value in [
        "",
        "0",
        "-1",
        "1MiB",
        " 64",
        "1.5",
        "+5",
        "18446744073709551616",
    ] {
        let message = copy_limit(Some(OsStr::new(value))).unwrap_err().to_string();
        assert!(message.contains(MAX_BYTES_ENV), "{message}");
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        assert!(copy_limit(Some(OsStr::from_bytes(b"\xff"))).is_err());
    }
}
