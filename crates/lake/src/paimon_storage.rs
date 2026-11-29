// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Process-local configuration for Paimon FileIO.
//!
//! # Public Only for Internal Use:
//! This is not a public API and is for internal use only; see [API policy] for details.
//! [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis

#![doc(hidden)]

use std::fmt;

use datafusion_common::{Result, plan_datafusion_err, plan_err};
use paimon::io::{FileIO, FileIOBuilder};
use url::Url;

use crate::stores::{StorageBindings, dataset_url};

/// S3 connection settings for Paimon FileIO.
///
/// An omitted endpoint uses the standard AWS S3 endpoint. An omitted region is
/// resolved by OpenDAL from `AWS_REGION` or `AWS_DEFAULT_REGION`.
///
/// # Public Only for Internal Use:
/// This is not a public API and is for internal use only; see [API policy] for details.
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
#[derive(Clone)]
pub struct PaimonStorageConfig {
    pub endpoint: Option<String>,
    pub region: Option<String>,
    pub access_key_id: String,
    pub secret_access_key: String,
    pub session_token: Option<String>,
    /// Use path-style addressing for S3-compatible endpoints such as MinIO.
    pub path_style: bool,
    /// Permit an explicitly configured plain HTTP endpoint.
    pub allow_http: bool,
}

impl fmt::Debug for PaimonStorageConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PaimonStorageConfig")
            .field("endpoint", &"[REDACTED]")
            .field("region", &self.region)
            .field("access_key_id", &"[REDACTED]")
            .field("secret_access_key", &"[REDACTED]")
            .field("session_token", &"[REDACTED]")
            .field("path_style", &self.path_style)
            .field("allow_http", &self.allow_http)
            .finish()
    }
}

impl fmt::Display for PaimonStorageConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

impl PaimonStorageConfig {
    /// Translate the settings into Paimon's S3 FileIO properties.
    /// The returned properties contain credentials and must stay local.
    ///
    /// # Public Only for Internal Use:
    /// This is not a public API and is for internal use only; see [API policy] for details.
    /// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
    #[doc(hidden)]
    pub fn to_file_io_props(&self) -> Result<Vec<(&'static str, String)>> {
        if self.access_key_id.is_empty() || self.secret_access_key.is_empty() {
            return plan_err!(
                "Paimon S3 storage requires an access key ID and secret key"
            );
        }
        // Supplying a default endpoint also prevents OpenDAL from substituting
        // an unchecked AWS_ENDPOINT_URL when it constructs the operator lazily.
        let endpoint = self
            .endpoint
            .as_deref()
            .unwrap_or("https://s3.amazonaws.com");
        let url = if endpoint.contains("://") {
            Url::parse(endpoint)
        } else {
            Url::parse(&format!("https://{endpoint}"))
        }
        .map_err(|_| plan_datafusion_err!("Invalid Paimon S3 endpoint"))?;
        if !matches!(url.scheme(), "http" | "https")
            || url.host_str().is_none()
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
        {
            return plan_err!("Paimon S3 requires a credential-free HTTP(S) endpoint");
        }
        if url.scheme() == "http" && !self.allow_http {
            return plan_err!("An HTTP Paimon S3 endpoint requires allow_http");
        }

        let mut props = vec![
            ("s3.endpoint", url.into()),
            ("s3.access-key", self.access_key_id.clone()),
            ("s3.secret-key", self.secret_access_key.clone()),
            ("s3.path-style-access", self.path_style.to_string()),
        ];
        props.extend(self.region.clone().map(|region| ("s3.region", region)));
        props.extend(
            self.session_token
                .clone()
                .map(|token| ("s3.session-token", token)),
        );
        Ok(props)
    }
}

/// Process-local S3 configurations scoped to Paimon table URLs.
///
/// # Public Only for Internal Use:
/// This is not a public API and is for internal use only; see [API policy] for details.
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
#[derive(Clone, Default)]
pub struct PaimonStorageConfigs {
    bindings: StorageBindings<PaimonStorageConfig>,
}

impl PaimonStorageConfigs {
    /// Bind a configuration to a scheme (`s3` or `s3://`) or a credential-free
    /// URL prefix. Registering the same binding again replaces it.
    ///
    /// # Public Only for Internal Use:
    /// This is not a public API and is for internal use only; see [API policy] for details.
    /// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
    #[doc(hidden)]
    pub fn register(
        &mut self,
        prefix_or_url: &str,
        config: PaimonStorageConfig,
    ) -> Result<()> {
        self.bindings
            .register(prefix_or_url, config, "Paimon storage")
    }

    /// Resolve the longest matching whole-segment path prefix within the URL
    /// authority, then fall back to the scheme binding.
    ///
    /// # Public Only for Internal Use:
    /// This is not a public API and is for internal use only; see [API policy] for details.
    /// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
    #[doc(hidden)]
    pub fn resolve(&self, url: &Url) -> Option<&PaimonStorageConfig> {
        self.bindings.resolve(url).map(|(_, config)| config)
    }

    pub(crate) fn file_io(&self, uri: &str) -> Result<Option<FileIO>> {
        if self.bindings.is_empty() {
            return Ok(None);
        }
        let url = dataset_url(uri, "Paimon storage")?;
        let Some(config) = self.resolve(&url) else {
            return Ok(None);
        };
        let io = FileIOBuilder::new(url.scheme())
            .with_props(config.to_file_io_props()?)
            .build()
            .map_err(crate::media::external)?;
        Ok(Some(io))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> PaimonStorageConfig {
        PaimonStorageConfig {
            endpoint: Some("https://storage-private.invalid".into()),
            region: Some("test-region".into()),
            access_key_id: "SENTINEL_ACCESS_KEY".into(),
            secret_access_key: "SENTINEL_SECRET_VALUE".into(),
            session_token: Some("SENTINEL_SESSION_TOKEN".into()),
            path_style: true,
            allow_http: false,
        }
    }

    #[test]
    fn debug_and_display_redact_storage_credentials() {
        let cfg = config();
        for output in [format!("{cfg:?}"), format!("{cfg}")] {
            assert!(output.contains("access_key_id: \"[REDACTED]\""));
            assert!(output.contains("secret_access_key: \"[REDACTED]\""));
            assert!(output.contains("session_token: \"[REDACTED]\""));
            assert!(!output.contains("SENTINEL_"));
            assert!(!output.contains("storage-private.invalid"));
        }
    }

    #[test]
    fn s3_properties_use_paimon_keys_and_require_http_opt_in() {
        let mut cfg = config();
        cfg.endpoint = Some("http://storage-private.invalid:9000".into());
        assert!(
            cfg.to_file_io_props()
                .unwrap_err()
                .to_string()
                .contains("allow_http")
        );
        cfg.allow_http = true;
        assert_eq!(
            cfg.to_file_io_props().unwrap(),
            [
                ("s3.endpoint", "http://storage-private.invalid:9000/".into()),
                ("s3.access-key", cfg.access_key_id.clone()),
                ("s3.secret-key", cfg.secret_access_key.clone()),
                ("s3.path-style-access", "true".into()),
                ("s3.region", "test-region".into()),
                ("s3.session-token", "SENTINEL_SESSION_TOKEN".into()),
            ]
        );
        cfg.endpoint = Some("https://user:password@storage-private.invalid".into());
        assert!(
            !cfg.to_file_io_props()
                .unwrap_err()
                .to_string()
                .contains("password")
        );
    }

    #[test]
    fn longest_segment_prefix_wins_with_scheme_fallback() {
        let mut configs = PaimonStorageConfigs::default();
        for (prefix, region) in [
            ("S3://", "scheme"),
            ("s3://bucket", "bucket"),
            ("s3://bucket/tables", "tables"),
            ("s3://bucket/tables/team/", "obsolete"),
            ("s3://bucket/tables/team", "team"),
        ] {
            configs
                .register(
                    prefix,
                    PaimonStorageConfig {
                        region: Some(region.into()),
                        ..config()
                    },
                )
                .unwrap();
        }
        for (uri, expected) in [
            ("s3://bucket/tables/team/table", Some("team")),
            ("s3://bucket/tables/teammate/table", Some("tables")),
            ("s3://bucket/tables_backup/table", Some("bucket")),
            ("s3://bucket:9000/tables/team/table", Some("scheme")),
            ("s3://other/tables/team/table", Some("scheme")),
            ("s3a://bucket/tables/team/table", None),
            ("s3://user:secret@bucket/table", None),
            ("s3://bucket/tables/team/table?credential=secret", None),
        ] {
            let url = Url::parse(uri).unwrap();
            assert_eq!(
                configs.resolve(&url).and_then(|cfg| cfg.region.as_deref()),
                expected,
                "{uri}",
            );
        }
        assert!(
            configs
                .register("s3://bucket/table?token=secret", config())
                .is_err()
        );
    }
}
