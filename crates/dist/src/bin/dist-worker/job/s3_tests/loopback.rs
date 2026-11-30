// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::path::Path;
use std::time::Duration;

use datafusion::arrow::array::Int32Array;
use datafusion::common::runtime::SpawnedTask;
use object_store::{Error as StoreError, ObjectStoreExt};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};

use super::{
    Command, Location, PlanningOptions, Result, StageJob, StorePath, Url,
    lance_s3_roundtrip,
};

const CHILD_ENDPOINT: &str = "DF_DIST_TEST_S3_LOOPBACK";
const DATASET: &str = "s3://lance-fixture/source%20data.lance";
const REJECT_COMMIT: &str = "lance_backfill_reports_a_rejected_conditional_manifest";
const PAIMON_READ: &str = "paimon_plans_and_replays_pinned_s3_snapshot";
const PAIMON_TABLE: &str = "s3://paimon-fixture/warehouse/items";
const PAIMON_REGION: &str = "us-west-2";

#[tokio::test]
async fn paimon_plans_and_replays_pinned_s3_snapshot() -> Result<()> {
    let Ok(endpoint) = std::env::var(CHILD_ENDPOINT) else {
        return run_child(
            PAIMON_READ,
            &[
                ("AWS_ENDPOINT_URL", "http://127.0.0.1:1"),
                ("AWS_REGION", PAIMON_REGION),
                ("AWS_SESSION_TOKEN", "fixture-session-token"),
                ("AWS_VIRTUAL_HOSTED_STYLE_REQUEST", "false"),
            ],
        )
        .await;
    };
    let planning_options = || PlanningOptions {
        sql: "SELECT id FROM items".into(),
        input_dialect: Default::default(),
        tables: vec![],
        stage_tables: vec![],
        stage_dlq_tables: vec![],
        lance_tables: vec![],
        paimon_tables: vec![format!("items={PAIMON_TABLE}")],
        sink: Default::default(),
        output_root: None,
    };
    let planned = StageJob::plan(planning_options()).await?;
    assert_eq!(planned.splits.len(), 2);
    let mut wire = Vec::new();
    crate::write_json(&mut wire, &planned)?;
    let job: StageJob = crate::read_json(wire.as_slice())?;
    let portable_bytes = std::iter::once(job.stage().plan_bytes.as_slice())
        .chain(job.splits.iter().map(|split| split.file_proto.as_slice()));
    for encoded in portable_bytes {
        for process_setting in [
            endpoint.as_str(),
            PAIMON_REGION,
            "fixture-key",
            "fixture-secret",
            "fixture-session-token",
        ] {
            assert!(
                !encoded
                    .windows(process_setting.len())
                    .any(|window| window == process_setting.as_bytes())
            );
        }
    }
    let store = Location::parse(PAIMON_TABLE)?.store()?;
    store
        .put(
            &StorePath::from("warehouse/items/snapshot/snapshot-2"),
            std::fs::read(fixture().join("snapshot/snapshot-2"))?.into(),
        )
        .await?;
    store
        .put(
            &StorePath::from("warehouse/items/snapshot/LATEST"),
            "2".into(),
        )
        .await?;
    assert_eq!(StageJob::plan(planning_options()).await?.splits.len(), 3);

    // Decode the transported job in a fresh worker (no planner table handle).
    let worker = job.worker()?;
    let mut ids = Vec::new();
    for split in &job.splits {
        let result = worker.execute_split(job.stage(), split).await?;
        for batch in result.batches {
            let values = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            ids.extend_from_slice(values.values());
        }
    }
    ids.sort_unstable();
    assert_eq!(ids, [7, 9, 42, 43]);

    // A fresh worker must reopen the pinned snapshot. It cannot fall back to
    // LATEST or leak the backend's response body if that snapshot is unreadable.
    store
        .put(&StorePath::from("reject-pinned-read"), "1".into())
        .await?;
    let message = job
        .worker()?
        .execute_split(job.stage(), &job.splits[0])
        .await
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("Paimon S3 reopen snapshot failed"),
        "{message}"
    );
    assert!(!message.contains("fixture-private-backend-body"));
    Ok(())
}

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
    if test == PAIMON_READ {
        command.env("AWS_ENDPOINT_URL_S3", &endpoint);
    }
    let serve = async {
        let mut objects = if test == PAIMON_READ {
            paimon_objects()?
        } else {
            BTreeMap::new()
        };
        loop {
            let (socket, _) = listener.accept().await?;
            respond(socket, &endpoint, &mut objects, test).await?;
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

fn fixture() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/paimon"
    ))
}

fn paimon_objects() -> Result<BTreeMap<String, Vec<u8>>> {
    let mut objects = BTreeMap::new();
    let mut directories = vec![fixture().to_path_buf()];
    while let Some(directory) = directories.pop() {
        for entry in std::fs::read_dir(directory)? {
            let entry = entry?;
            let path = entry.path();
            if entry.file_type()?.is_dir() {
                directories.push(path);
                continue;
            }
            let relative = path.strip_prefix(fixture()).unwrap().to_str().unwrap();
            if relative != "snapshot/snapshot-2" {
                let bytes = if relative == "snapshot/LATEST" {
                    b"1".to_vec()
                } else {
                    std::fs::read(&path)?
                };
                objects.insert(format!("warehouse/items/{relative}"), bytes);
            }
        }
    }
    Ok(objects)
}

async fn respond(
    socket: TcpStream,
    endpoint: &str,
    objects: &mut BTreeMap<String, Vec<u8>>,
    test: &str,
) -> Result<()> {
    let mut request = BufReader::new(socket);
    let mut line = String::new();
    request.read_line(&mut line).await?;
    let mut request_line = line.split_whitespace();
    let method = request_line.next().unwrap().to_owned();
    let uri =
        Url::parse(&format!("http://fixture{}", request_line.next().unwrap())).unwrap();
    let query: BTreeMap<_, _> = uri.query_pairs().collect();
    let bucket_path = if test == PAIMON_READ {
        "/paimon-fixture"
    } else {
        "/lance-fixture"
    };
    let key = uri.path().strip_prefix(bucket_path).unwrap();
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
    if test == PAIMON_READ {
        assert!(
            headers["authorization"]
                .contains(&format!("/{PAIMON_REGION}/s3/aws4_request"))
        );
        assert!(
            headers
                .get("x-amz-security-token")
                .is_some_and(|token| token == "fixture-session-token")
        );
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
        "GET"
            if test == PAIMON_READ
                && key == "warehouse/items/snapshot/snapshot-1"
                && objects.contains_key("reject-pinned-read") =>
        {
            body = b"<Error><Code>AccessDenied</Code><Message>fixture-private-backend-body</Message></Error>".to_vec();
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
            if (commit && test == REJECT_COMMIT) || (create && objects.contains_key(&key))
            {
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
