// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::time::Duration;

use datafusion::common::runtime::SpawnedTask;
use object_store::{Error as StoreError, ObjectStoreExt};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};

use super::{Command, Location, Result, StorePath, Url, lance_s3_roundtrip};

const CHILD_ENDPOINT: &str = "DF_DIST_TEST_S3_LOOPBACK";
const DATASET: &str = "s3://lance-fixture/source%20data.lance";
const REJECT_COMMIT: &str = "lance_backfill_reports_a_rejected_conditional_manifest";

#[tokio::test]
async fn lance_backfill_uses_conditional_put_by_default() -> Result<()> {
    if std::env::var_os(CHILD_ENDPOINT).is_none() {
        return run_child("lance_backfill_uses_conditional_put_by_default", &[]).await;
    }
    let location = Location::parse(DATASET)?;
    let store = location.store()?;
    lance_s3_roundtrip(store.clone(), false).await?;

    let from = StorePath::from("staged");
    let to = StorePath::from("published");
    store.put(&from, "first".into()).await?;
    store.copy_if_not_exists(&from, &to).await?;
    store.put(&from, "second".into()).await?;
    assert!(matches!(
        store.copy_if_not_exists(&from, &to).await,
        Err(StoreError::AlreadyExists { .. })
    ));
    assert_eq!(store.get(&to).await?.bytes().await?.as_ref(), b"first");

    let from = StorePath::from("wrong-head-size");
    let to = StorePath::from("never-published");
    store.put(&from, "size".into()).await?;
    let error = store.copy_if_not_exists(&from, &to).await.unwrap_err();
    assert!(
        error
            .to_string()
            .contains("read 4 bytes but HEAD reported 1 bytes")
    );
    assert!(matches!(
        store.head(&to).await,
        Err(StoreError::NotFound { .. })
    ));
    Ok(())
}

#[tokio::test]
async fn lance_backfill_reports_a_rejected_conditional_manifest() -> Result<()> {
    if std::env::var_os(CHILD_ENDPOINT).is_none() {
        return run_child(REJECT_COMMIT, &[]).await;
    }
    lance_s3_roundtrip(Location::parse(DATASET)?.store()?, true).await
}

#[tokio::test]
async fn lance_backfill_diagnoses_explicit_multipart_411() -> Result<()> {
    let Ok(endpoint) = std::env::var(CHILD_ENDPOINT) else {
        return run_child(
            "lance_backfill_diagnoses_explicit_multipart_411",
            &[("AWS_COPY_IF_NOT_EXISTS", "multipart")],
        )
        .await;
    };
    let location = Location::parse(DATASET)?;
    let message = lance_s3_roundtrip(location.store()?, false)
        .await
        .unwrap_err()
        .to_string();
    for expected in [
        "Write Lance backfill fragment 0",
        location.0.as_str(),
        "Generic",
        "HTTP 411",
        "MissingContentLength",
    ] {
        assert!(message.contains(expected), "{message}");
    }
    for excluded in [
        endpoint.as_str(),
        "127.0.0.1",
        "uploadId",
        "X-Amz-Signature",
        "gateway echo",
    ] {
        assert!(!message.contains(excluded), "{message}");
    }
    Ok(())
}

#[tokio::test]
async fn lance_backfill_explains_create_copy_limit() -> Result<()> {
    const LIMIT_ENV: &str = "DF_DIST_S3_CREATE_COPY_MAX_BYTES";
    if std::env::var_os(CHILD_ENDPOINT).is_none() {
        return run_child(
            "lance_backfill_explains_create_copy_limit",
            &[(LIMIT_ENV, "1")],
        )
        .await;
    }
    let location = Location::parse(DATASET)?;
    let message = lance_s3_roundtrip(location.store()?, false)
        .await
        .unwrap_err()
        .to_string();
    for expected in [
        "Write Lance backfill fragment 0",
        DATASET,
        "above the 1-byte limit",
        LIMIT_ENV,
    ] {
        assert!(message.contains(expected), "{message}");
    }
    assert!(!message.contains("127.0.0.1"), "{message}");
    Ok(())
}

async fn run_child(test: &str, settings: &[(&str, &str)]) -> Result<()> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let endpoint = format!("http://{}", listener.local_addr()?);
    let mut command = Command::new(std::env::current_exe()?);
    command
        .args([
            "--exact",
            &format!("job::s3_tests::loopback::{test}"),
            "--nocapture",
        ])
        .env_clear()
        .envs([
            (CHILD_ENDPOINT, endpoint.as_str()),
            ("AWS_ENDPOINT", endpoint.as_str()),
            ("AWS_REGION", "us-east-1"),
            ("AWS_ACCESS_KEY_ID", "fixture-key"),
            ("AWS_SECRET_ACCESS_KEY", "fixture-secret"),
            ("AWS_ALLOW_HTTP", "true"),
            ("AWS_DISABLE_BULK_DELETE", "true"),
        ])
        .envs(settings.iter().copied());
    let serve = async {
        let mut objects = BTreeMap::new();
        loop {
            let (socket, _) = listener.accept().await?;
            respond(socket, &endpoint, &mut objects, test == REJECT_COMMIT).await?;
        }
    };
    tokio::time::timeout(Duration::from_secs(30), async {
        tokio::select! {
            result = serve => result,
            output = SpawnedTask::spawn_blocking(move || command.output()) => {
                let output = output.map_err(std::io::Error::other)??;
                let stdout = String::from_utf8_lossy(&output.stdout);
                assert!(
                    output.status.success() && stdout.contains("1 passed"),
                    "{stdout}\n{}",
                    String::from_utf8_lossy(&output.stderr)
                );
                Ok(())
            }
        }
    })
    .await
    .expect("loopback S3 test timed out")
}

async fn respond(
    socket: TcpStream,
    endpoint: &str,
    objects: &mut BTreeMap<String, Vec<u8>>,
    reject_commit: bool,
) -> Result<()> {
    let mut request = BufReader::new(socket);
    let mut line = String::new();
    request.read_line(&mut line).await?;
    let mut request_line = line.split_whitespace();
    let method = request_line.next().unwrap().to_owned();
    let uri =
        Url::parse(&format!("http://fixture{}", request_line.next().unwrap())).unwrap();
    let query: BTreeMap<_, _> = uri.query_pairs().collect();
    let key = uri.path().strip_prefix("/lance-fixture").unwrap();
    let key = StorePath::from_url_path(key)?.to_string();
    let mut headers = BTreeMap::new();
    loop {
        line.clear();
        assert_ne!(request.read_line(&mut line).await?, 0);
        if line == "\r\n" {
            break;
        }
        let (name, value) = line.split_once(':').unwrap();
        headers.insert(name.to_ascii_lowercase(), value.trim().to_owned());
    }
    let mut payload = vec![
        0;
        headers
            .get("content-length")
            .map_or(0, |n| n.parse().unwrap())
    ];
    request.read_exact(&mut payload).await?;

    let mut extra = String::new();
    let mut body = Vec::new();
    let status = match method.as_str() {
        "GET" if query.contains_key("list-type") => {
            let prefix = query.get("prefix").map_or("", |s| s.as_ref());
            let after = query.get("start-after").map_or("", |s| s.as_ref());
            let delimiter = query.get("delimiter").map(|value| value.as_ref());
            let mut prefixes = BTreeSet::new();
            let mut xml =
                String::from("<ListBucketResult><IsTruncated>false</IsTruncated>");
            for (key, bytes) in objects
                .iter()
                .filter(|(key, _)| key.starts_with(prefix) && key.as_str() > after)
            {
                if let Some(delimiter) = delimiter
                    && let Some(end) = key[prefix.len()..].find(delimiter)
                {
                    prefixes.insert(&key[..prefix.len() + end + delimiter.len()]);
                    continue;
                }
                write!(
                    xml,
                    "<Contents><Key>{key}</Key><LastModified>2026-01-01T00:00:00Z</LastModified><ETag>&quot;fixture&quot;</ETag><Size>{}</Size></Contents>",
                    bytes.len()
                )
                .unwrap();
            }
            for prefix in prefixes {
                write!(
                    xml,
                    "<CommonPrefixes><Prefix>{prefix}</Prefix></CommonPrefixes>"
                )
                .unwrap();
            }
            xml.push_str("</ListBucketResult>");
            body = xml.into_bytes();
            "200 OK"
        }
        "GET" if query.contains_key("versionId") => {
            println!("loopback S3 reply: version-specific GET -> 403 AccessDenied");
            body = b"<Error><Code>AccessDenied</Code></Error>".to_vec();
            "403 Forbidden"
        }
        "HEAD" | "GET" => match objects.get(&key) {
            Some(bytes) => {
                extra.push_str("ETag: \"fixture\"\r\nLast-Modified: Thu, 01 Jan 2026 00:00:00 GMT\r\n");
                if method == "HEAD" && key == "staged" {
                    extra.push_str("x-amz-version-id: fixture-version\r\n");
                }
                if let Some(range) = headers.get("range") {
                    let (start, end) = range
                        .strip_prefix("bytes=")
                        .unwrap()
                        .split_once('-')
                        .unwrap();
                    let start: usize = start.parse().unwrap();
                    let end = end
                        .parse::<usize>()
                        .unwrap_or(bytes.len() - 1)
                        .min(bytes.len() - 1);
                    write!(
                        extra,
                        "Content-Range: bytes {start}-{end}/{}\r\n",
                        bytes.len()
                    )
                    .unwrap();
                    body.extend_from_slice(&bytes[start..=end]);
                    "206 Partial Content"
                } else {
                    body.extend_from_slice(bytes);
                    if method == "HEAD" && key == "wrong-head-size" {
                        body.truncate(1);
                    }
                    "200 OK"
                }
            }
            None => "404 Not Found",
        },
        "POST" if query.contains_key("uploads") => {
            assert_eq!(headers.get("content-length").map(String::as_str), Some("0"));
            body = b"<InitiateMultipartUploadResult><UploadId>fixture-upload</UploadId></InitiateMultipartUploadResult>".to_vec();
            "200 OK"
        }
        "PUT"
            if query.contains_key("partNumber")
                && query.contains_key("uploadId")
                && headers.contains_key("x-amz-copy-source")
                && !headers.contains_key("content-length") =>
        {
            println!(
                "loopback S3 reply: UploadPartCopy without Content-Length -> 411 MissingContentLength"
            );
            body = format!(
                "<Error><Code>MissingContentLength</Code><Message>gateway echo {endpoint}/lance-fixture/{key}?uploadId=fixture-upload&amp;X-Amz-Signature=fixture-signature</Message></Error>"
            ).into_bytes();
            "411 Length Required"
        }
        "PUT" if query.is_empty() => {
            let create = headers
                .get("if-none-match")
                .is_some_and(|value| value == "*");
            let commit = key.ends_with("/_versions/18446744073709551613.manifest")
                || key.ends_with("/_versions/2.manifest");
            if key.contains("/data/backfill-") || key == "published" || commit {
                assert!(create, "backfill publication requires If-None-Match: *");
            }
            if (commit && reject_commit) || (create && objects.contains_key(&key)) {
                body = b"<Error><Code>PreconditionFailed</Code></Error>".to_vec();
                "412 Precondition Failed"
            } else {
                objects.insert(key, payload);
                extra.push_str("ETag: \"fixture\"\r\n");
                "200 OK"
            }
        }
        "DELETE" => {
            if query.is_empty() {
                objects.remove(&key);
            }
            "204 No Content"
        }
        _ => panic!("unexpected loopback S3 request: {method} {uri}"),
    };
    let response = format!(
        "HTTP/1.1 {status}\r\nConnection: close\r\nContent-Length: {}\r\n{extra}\r\n",
        body.len()
    );
    let socket = request.get_mut();
    socket.write_all(response.as_bytes()).await?;
    if method != "HEAD" {
        socket.write_all(&body).await?;
    }
    Ok(())
}
