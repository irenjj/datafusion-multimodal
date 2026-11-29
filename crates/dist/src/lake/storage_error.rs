// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::error::Error;
use std::fmt::Write;

use datafusion::common::{DataFusionError, exec_datafusion_err};
use object_store::{Error as StoreError, path::Path};
use url::Url;

pub(super) fn storage_error(
    uri: &Url,
    operation: &str,
    error: DataFusionError,
) -> DataFusionError {
    let s3 = uri.scheme() == "s3";
    let sources = || std::iter::successors(error.source(), |&source| source.source());
    let lance = sources().find_map(|source| source.downcast_ref::<lance::Error>());
    if !s3 && lance.is_none() {
        if matches!(error.find_root(), DataFusionError::NotImplemented(message)
            if message.starts_with("Not supported: "))
        {
            // Lake maps Lance NotSupported to a DataFusion string error.
            return exec_datafusion_err!("{operation}: NotSupported");
        }
        return error;
    }
    let mut location = if s3 {
        format!(
            " at s3://{}{}",
            uri.host_str().unwrap_or_default(),
            uri.path()
        )
    } else {
        String::new()
    };
    let Some(store_error) =
        sources().find_map(|source| source.downcast_ref::<StoreError>())
    else {
        let root = error.find_root();
        if s3 && let DataFusionError::Plan(message) = root {
            return match sanitized_plan_reason(message) {
                Some(reason) => {
                    exec_datafusion_err!("{operation}{location}: Plan, {reason}")
                }
                None => exec_datafusion_err!("{operation}{location}: Plan"),
            };
        }
        let reason = if let Some(lance) = lance {
            lance_error_variant(lance)
        } else if sources().any(|source| source.is::<std::io::Error>()) {
            "IoError"
        } else {
            match root {
                DataFusionError::Plan(_) => "Plan",
                DataFusionError::Execution(message)
                    if message.starts_with(
                        "Lance backfill winner size or checksum differs at ",
                    ) =>
                {
                    "Lance backfill winner size or checksum differs"
                }
                DataFusionError::Execution(message)
                    if message
                        .starts_with("Lance backfill winner row count differs at ") =>
                {
                    "Lance backfill winner row count differs"
                }
                DataFusionError::External(_) => "External",
                DataFusionError::Execution(_) => "Execution",
                DataFusionError::NotImplemented(_) => "NotImplemented",
                DataFusionError::ArrowError(..) => "ArrowError",
                DataFusionError::ParquetError(_) => "ParquetError",
                _ => "DataFusionError",
            }
        };
        return exec_datafusion_err!("{operation}{location}: {reason}");
    };

    let (variant, path) = store_error_variant(store_error);
    if s3 && let Some(path) = path.and_then(|path| relative_object_path(uri, path)) {
        location.truncate(location.trim_end_matches('/').len());
        write!(location, "/{path}").unwrap();
    }
    let mut reason = variant.to_owned();
    if let Some(source) =
        std::iter::successors(store_error.source(), |&source| source.source()).last()
    {
        #[cfg(feature = "s3")]
        if let Some(error) =
            source.downcast_ref::<crate::s3_create_copy::CreateCopyError>()
        {
            return exec_datafusion_err!("{operation}{location}: {variant}, {error}");
        }
        // The S3 HTTP response error type is private. Only emit validated fields
        // from its Display since request URLs and gateway responses can echo secrets.
        if !source.is::<lance::Error>()
            && let Some((status, code)) = s3_response_fields(&source.to_string())
        {
            if let Some(status) = status {
                write!(reason, ", HTTP {status}").unwrap();
            }
            if let Some(code) = code {
                write!(reason, ", S3 code {code}").unwrap();
            }
        }
    }
    exec_datafusion_err!("{operation}{location}: {reason}")
}

fn sanitized_plan_reason(message: &str) -> Option<&str> {
    if message.trim().is_empty()
        || message.len() > 256
        || !message.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || b" _.,:;()'\"-=<>/*+%?".contains(&byte)
        })
        || message.contains("//")
        || message
            .as_bytes()
            .windows(3)
            .any(|bytes| bytes[0] == b'%' && bytes[1..].iter().all(u8::is_ascii_hexdigit))
    {
        return None;
    }

    let has_url_scheme = message.split_inclusive(':').any(|prefix| {
        prefix.strip_suffix(':').is_some_and(|prefix| {
            prefix
                .rsplit(|ch: char| {
                    !ch.is_ascii_alphanumeric() && !matches!(ch, '+' | '-' | '.')
                })
                .next()
                .is_some_and(|token| {
                    token
                        .as_bytes()
                        .first()
                        .is_some_and(u8::is_ascii_alphabetic)
                })
        })
    });
    let lower = message.to_ascii_lowercase();
    if has_url_scheme
        || [
            "signature",
            "credential",
            "token",
            "secret",
            "password",
            "authorization",
            "x-amz-",
            "access key",
            "access_key",
            "accesskey",
            "api key",
            "api_key",
            "api-key",
            "apikey",
            "bearer",
        ]
        .iter()
        .any(|keyword| lower.contains(keyword))
    {
        return None;
    }

    // Preserve the existing stable diagnostic for the numeric Lance conflict.
    Some(if stale_lance_baseline(message) {
        "Lance backfill baseline is stale"
    } else {
        message
    })
}

fn stale_lance_baseline(message: &str) -> bool {
    message
        .strip_prefix("Lance backfill baseline ")
        .and_then(|message| message.split_once(" is stale. Latest version is "))
        .is_some_and(|(base, latest)| {
            base.parse::<u64>().is_ok() && latest.parse::<u64>().is_ok()
        })
}

fn lance_error_variant(error: &lance::Error) -> &'static str {
    match error {
        lance::Error::CommitConflict { .. } => "CommitConflict",
        lance::Error::RetryableCommitConflict { .. } => "RetryableCommitConflict",
        lance::Error::Arrow { .. } => "Arrow",
        lance::Error::Schema { .. } => "Schema",
        lance::Error::SchemaMismatch { .. } => "SchemaMismatch",
        lance::Error::InvalidInput { .. } => "InvalidInput",
        lance::Error::IO { .. } => "IO",
        lance::Error::NotFound { .. } => "NotFound",
        lance::Error::DatasetNotFound { .. } => "DatasetNotFound",
        lance::Error::DatasetAlreadyExists { .. } => "DatasetAlreadyExists",
        lance::Error::VersionNotFound { .. } => "VersionNotFound",
        lance::Error::IndexNotFound { .. } => "IndexNotFound",
        lance::Error::Index { .. } => "Index",
        lance::Error::CorruptFile { .. } => "CorruptFile",
        lance::Error::InvalidTableLocation { .. } => "InvalidTableLocation",
        lance::Error::NotSupported { .. } => "NotSupported",
        lance::Error::Shared { source } => lance_error_variant(source),
        _ => "LanceError",
    }
}

#[cfg(test)]
#[test]
fn lance_diagnostics_use_variant_names_and_drop_source_text() {
    use datafusion::arrow::error::ArrowError;

    let secret = "https://user:fake-token@private.example/?X-Amz-Signature=secret";
    for (error, label) in [
        (
            lance::Error::commit_conflict_source(5, std::io::Error::other(secret).into()),
            "CommitConflict",
        ),
        (
            lance::Error::from(ArrowError::CastError(secret.into())),
            "Arrow",
        ),
        (lance::Error::schema(secret), "Schema"),
        (lance::Error::invalid_input(secret), "InvalidInput"),
        (lance::Error::io(secret), "IO"),
        (lance::Error::not_found(secret), "NotFound"),
        (
            lance::Error::dataset_already_exists(secret),
            "DatasetAlreadyExists",
        ),
        (lance::Error::internal(secret), "LanceError"),
    ] {
        let error = DataFusionError::External(Box::new(error)).context("layer");
        let uri = Url::parse("s3://fixture/dataset").unwrap();
        let rendered = storage_error(&uri, "Publish", error).to_string();
        assert!(
            rendered.ends_with(&format!("Publish at {uri}: {label}")),
            "{rendered}"
        );
        assert!(!rendered.contains(secret), "{rendered}");
    }
    let uri = Url::parse("file:///fixture/dataset").unwrap();
    let error = DataFusionError::External(Box::new(lance::Error::invalid_input(secret)));
    let rendered = storage_error(&uri, "Publish", error).to_string();
    assert!(rendered.ends_with("Publish: InvalidInput"), "{rendered}");
}

fn store_error_variant(error: &StoreError) -> (&'static str, Option<&str>) {
    match error {
        StoreError::Generic { .. } => ("Generic", None),
        StoreError::NotFound { path, .. } => ("NotFound", Some(path)),
        StoreError::InvalidPath { .. } => ("InvalidPath", None),
        StoreError::JoinError { .. } => ("JoinError", None),
        StoreError::NotSupported { .. } => ("NotSupported", None),
        StoreError::NotImplemented { .. } => ("NotImplemented", None),
        StoreError::AlreadyExists { path, .. } => ("AlreadyExists", Some(path)),
        StoreError::Precondition { path, .. } => ("Precondition", Some(path)),
        StoreError::NotModified { path, .. } => ("NotModified", Some(path)),
        StoreError::PermissionDenied { path, .. } => {
            ("PermissionDenied (access denied)", Some(path))
        }
        StoreError::Unauthenticated { path, .. } => ("Unauthenticated", Some(path)),
        StoreError::UnknownConfigurationKey { .. } => ("UnknownConfigurationKey", None),
        _ => ("ObjectStoreError", None),
    }
}

fn relative_object_path(uri: &Url, path: &str) -> Option<String> {
    let root = Path::from_url_path(uri.path()).ok()?;
    let path = Path::parse(path).ok()?;
    let suffix = path.prefix_match(&root)?;
    let mut relative = Vec::new();
    for segment in suffix {
        let segment = segment.as_ref();
        if !segment.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_')
        }) {
            return None;
        }
        relative.push(segment.to_owned());
    }
    (!relative.is_empty()).then(|| relative.join("/"))
}

fn s3_response_fields(display: &str) -> Option<(Option<u16>, Option<&str>)> {
    let response = match display.strip_prefix("Error performing ") {
        Some(request) => request.split_once(" - ")?.1,
        None => display,
    };
    let (status, body) = if let Some(response) =
        response.strip_prefix("Server returned non-2xx status code: ")
    {
        let (status, body) = response.split_once(": ")?;
        let status = status.split(' ').next()?;
        if status.len() != 3 || !status.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        let status = status
            .parse::<u16>()
            .ok()
            .filter(|status| (100..=599).contains(status))?;
        (Some(status), body)
    } else {
        (
            None,
            response.strip_prefix("Server returned error response: ")?,
        )
    };
    let code = body
        .split_once("<Code>")
        .and_then(|(_, body)| body.split_once("</Code>"))
        .map(|(code, _)| code)
        .filter(|code| {
            (1..=64).contains(&code.len())
                && code.bytes().all(|byte| byte.is_ascii_alphanumeric())
        });
    Some((status, code))
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_DATASET_URI: &str = "s3://fixture/source%20data.lance";
    const COPY_FRAGMENT: &str = "Write Lance backfill fragment 3 with copy-if-not-exists";
    const GATEWAY_ECHO: &str = "http://10.1.2.3:9000/fixture/source?uploadId=abc&X-Amz-Signature=deadbeef&X-Amz-Security-Token=fake-token Authorization: Credential=fake-key Signature=fake-signature";

    #[test]
    fn s3_plan_preserves_validated_reasons() {
        let uri = Url::parse(TEST_DATASET_URI).unwrap();
        for reason in [
            "Backfill column \"x\" already exists",
            "Lance backfill source snapshot is stale",
            "Lance backfill baseline 7 is stale. Latest version is 8",
        ] {
            let expected = if reason.starts_with("Lance backfill baseline") {
                "Lance backfill baseline is stale"
            } else {
                reason
            };
            let error = DataFusionError::Plan(reason.into()).context(GATEWAY_ECHO);
            let message = storage_error(&uri, "Publish", error).to_string();
            assert!(
                message.ends_with(&format!("Publish at {uri}: Plan, {expected}")),
                "{message}"
            );
        }
    }

    #[test]
    fn s3_plan_reason_uses_the_root_through_a_lance_error() {
        let uri = Url::parse(TEST_DATASET_URI).unwrap();
        let reason = "Lance backfill source snapshot is stale";
        let cause = DataFusionError::Plan(reason.into());
        let error =
            DataFusionError::External(Box::new(lance::Error::io_source(Box::new(cause))));
        assert!(matches!(error.find_root(), DataFusionError::Plan(_)));
        let message = storage_error(&uri, "Publish", error).to_string();
        assert!(
            message.ends_with(&format!("Publish at {uri}: Plan, {reason}")),
            "{message}"
        );
    }

    #[test]
    fn s3_plan_drops_the_entire_reason_if_any_part_is_unsafe() {
        let uri = Url::parse(TEST_DATASET_URI).unwrap();
        for reason in [
            "Dataset s3://private-bucket/example.lance".into(),
            GATEWAY_ECHO.into(),
            "Endpoint http://10.1.2.3:9000".into(),
            "X-Amz-Signature=deadbeef".into(),
            "CrEdEnTiAl=fake-key".into(),
            "Password=fake-pw".into(),
            "Secret=fake-secret".into(),
            "TOKEN=fake-token".into(),
            "Authorization fake-auth".into(),
            "X-Amz-Date=fake-date".into(),
            "Contact mailto:private.example".into(),
            "Uri custom+v1.2:private-endpoint".into(),
            "Uri http%3A%2F%2Fprivate.example".into(),
            "Uri //private.example/path".into(),
            "User me@private.example".into(),
            "Plan\nprivate-stack".into(),
            "Plan\tprivate-stack".into(),
            "Plan café".into(),
            format!("Plan {}", "x".repeat(252)),
        ] {
            let error = DataFusionError::Plan(reason);
            let message = storage_error(&uri, "Publish", error).to_string();
            assert!(
                message.ends_with(&format!("Publish at {uri}: Plan")),
                "{message}"
            );
        }
    }

    #[test]
    fn s3_copy_failure_retains_only_status_and_validated_error_code() {
        let uri = Url::parse(TEST_DATASET_URI).unwrap();
        let error = DataFusionError::External(Box::new(object_store::Error::Generic {
            store: "S3",
            source: format!(
                "Error performing PUT {GATEWAY_ECHO} - Server returned non-2xx status code: 411 Length Required: <Error><Code>MissingContentLength</Code><Message>private gateway body {GATEWAY_ECHO}</Message></Error>"
            )
            .into(),
        }))
        .context(GATEWAY_ECHO);
        let message = storage_error(&uri, COPY_FRAGMENT, error).to_string();
        for expected in [
            COPY_FRAGMENT,
            TEST_DATASET_URI,
            "Generic",
            "HTTP 411",
            "MissingContentLength",
        ] {
            assert!(message.contains(expected), "{message}");
        }
        for excluded in [
            "10.1.2.3",
            "9000",
            "uploadId",
            "deadbeef",
            "Signature=",
            "Credential=",
            "fake-key",
            "fake-signature",
            "X-Amz-Security-Token",
            "fake-token",
            "Authorization",
            "private gateway body",
        ] {
            assert!(!message.contains(excluded), "{message}");
        }
    }

    #[test]
    fn s3_copy_failure_rejects_invalid_status_and_error_codes() {
        let uri = Url::parse(TEST_DATASET_URI).unwrap();
        for (status, code) in [
            ("4110", "OversizedStatus".to_owned()),
            ("411 Length Required", "Invalid-Code".to_owned()),
            ("411 Length Required", "a".repeat(65)),
            ("411 Length Required", "Bad.Code".to_owned()),
        ] {
            let error = DataFusionError::ObjectStore(Box::new(object_store::Error::Generic {
                store: "S3",
                source: format!(
                    "Server returned non-2xx status code: {status}: <Error><Code>{code}</Code><Message>{GATEWAY_ECHO}</Message></Error>"
                )
                .into(),
            }));
            let message = storage_error(&uri, COPY_FRAGMENT, error).to_string();
            assert!(message.contains("Generic"), "{message}");
            assert_eq!(
                message.contains("HTTP 411"),
                status.starts_with("411 "),
                "{message}"
            );
            assert!(!message.contains(&code), "{message}");
            assert!(!message.contains("10.1.2.3"), "{message}");
        }
    }

    #[test]
    fn s3_lance_io_failure_retains_category_without_gateway_details() {
        let uri = Url::parse(TEST_DATASET_URI).unwrap();
        let lance = lance::Error::io_source(std::io::Error::other(GATEWAY_ECHO).into());
        let error = DataFusionError::External(Box::new(lance)).context(GATEWAY_ECHO);
        let message = storage_error(&uri, COPY_FRAGMENT, error).to_string();
        assert!(message.contains(COPY_FRAGMENT), "{message}");
        assert!(message.contains(TEST_DATASET_URI), "{message}");
        assert!(message.contains(": IO"), "{message}");
        assert!(!message.contains("10.1.2.3"), "{message}");
        assert!(!message.contains("fake-key"), "{message}");
    }

    #[test]
    fn s3_publication_failure_reports_operation_and_path_without_gateway_body() {
        let uri = Url::parse("s3://fixture/source%20data.lance").unwrap();
        let error =
            DataFusionError::External(Box::new(object_store::Error::PermissionDenied {
                path: "source data.lance/data/columns.lance".into(),
                source: "gateway echoed fixture-credential".into(),
            }))
            .context("CopyMode::Create failed");
        let error =
            storage_error(&uri, "Write fragment 3 with copy-if-not-exists", error);
        let message = error.to_string();
        assert!(
            message.contains("Write fragment 3 with copy-if-not-exists"),
            "{message}"
        );
        assert!(message.contains(uri.as_str()), "{message}");
        assert!(message.contains("/data/columns.lance"), "{message}");
        assert!(message.contains("PermissionDenied"), "{message}");
        assert!(message.contains("access denied"), "{message}");
        assert!(!message.contains("fixture-credential"));
    }
}
