// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::HashMap;
use std::fmt;
use std::path::Path as FsPath;
use std::sync::Arc;

use async_trait::async_trait;
use datafusion_common::{Result, plan_datafusion_err, plan_err};
use lance::dataset::builder::DatasetBuilder;
use lance::session::Session;
use lance_io::object_store::{
    DEFAULT_CLOUD_IO_PARALLELISM, ObjectStore as LanceObjectStore, ObjectStoreParams,
    ObjectStoreProvider, ObjectStoreRegistry, StorageOptions, uri_to_url,
};
use lance_table_runtime::{TableBuilder, TableSession};
use object_store::{ObjectStore, path::Path};
use url::Url;

type Store = Arc<dyn ObjectStore>;

pub(crate) fn dataset_url(uri: &str, operation: &str) -> Result<Url> {
    let url = if FsPath::new(uri).is_absolute() {
        Url::from_file_path(uri).ok()
    } else {
        Url::parse(uri).ok()
    }
    .ok_or_else(|| {
        plan_datafusion_err!("{operation} requires an absolute dataset URI")
    })?;
    if url.cannot_be_a_base()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return plan_err!("{operation} requires a credential-free dataset URI");
    }
    Ok(url)
}

/// Process-local object stores for Lance dataset URLs.
///
/// # Public Only for Internal Use:
///
/// This is not a public API and is for internal use only; see [API policy] for details.
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
#[derive(Clone, Default)]
pub struct LakeObjectStores {
    bindings: StorageBindings<Store>,
}

impl fmt::Debug for LakeObjectStores {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LakeObjectStores")
            .field("schemes", &self.bindings.schemes.keys())
            .finish_non_exhaustive()
    }
}

impl LakeObjectStores {
    /// Bind a store to a scheme (`s3` or `s3://`) or a credential-free URL prefix.
    /// The store receives the entire object key below the URL authority. An S3
    /// client bound to one bucket should be registered under that bucket's URL.
    /// Registering the same prefix again replaces its previous binding.
    ///
    /// # Errors
    /// Returns an error for an invalid scheme, URL, or object key prefix.
    ///
    /// # Public Only for Internal Use:
    ///
    /// This is not a public API and is for internal use only; see [API policy] for details.
    /// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
    #[doc(hidden)]
    pub fn register(
        &mut self,
        prefix_or_url: &str,
        store: Arc<dyn ObjectStore>,
    ) -> Result<()> {
        self.bindings
            .register(prefix_or_url, store, "Lake object store")
    }

    /// Resolve the most specific matching URL prefix, then the scheme binding.
    /// URL prefixes match whole path segments within the same authority.
    ///
    /// # Public Only for Internal Use:
    ///
    /// This is not a public API and is for internal use only; see [API policy] for details.
    /// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
    #[doc(hidden)]
    pub fn resolve(&self, url: &Url) -> Option<Arc<dyn ObjectStore>> {
        self.bindings
            .resolve(url)
            .map(|(_, store)| Arc::clone(store))
    }

    pub(crate) fn matches_uri(&self, uri: &str) -> bool {
        !self.bindings.is_empty()
            && uri_to_url(uri).is_ok_and(|url| self.bindings.resolve(&url).is_some())
    }

    pub(crate) fn lance_builder(&self, uri: &str) -> DatasetBuilder {
        let builder = DatasetBuilder::from_uri(uri);
        if self.bindings.is_empty() {
            return builder;
        }
        let session = Session::default();
        self.install_providers(&session.store_registry());
        builder.with_session(Arc::new(session))
    }

    pub(crate) fn lance_table_builder(&self, uri: &Url) -> TableBuilder {
        let builder = TableBuilder::from_uri(uri.as_str());
        if self.bindings.is_empty() {
            return builder;
        }
        let session = TableSession::default();
        self.install_providers(&session.store_registry());
        builder.with_session(Arc::new(session))
    }

    fn install_providers(&self, registry: &ObjectStoreRegistry) {
        for (scheme, stores) in &self.bindings.schemes {
            let fallback = registry.get_provider(scheme);
            registry.insert(
                scheme,
                Arc::new(LanceStoreProvider {
                    stores: Arc::clone(stores),
                    fallback,
                }),
            );
        }
    }
}

#[derive(Clone)]
pub(crate) struct StorageBindings<T> {
    schemes: HashMap<String, Arc<SchemeBindings<T>>>,
}

impl<T> Default for StorageBindings<T> {
    fn default() -> Self {
        Self {
            schemes: HashMap::new(),
        }
    }
}

impl<T: Clone> StorageBindings<T> {
    pub(crate) fn register(
        &mut self,
        prefix_or_url: &str,
        value: T,
        label: &str,
    ) -> Result<()> {
        let scheme = prefix_or_url.strip_suffix("://").unwrap_or(prefix_or_url);
        if scheme
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphabetic)
            && scheme.bytes().all(|byte| {
                byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'-' | b'.')
            })
        {
            Arc::make_mut(self.schemes.entry(scheme.to_ascii_lowercase()).or_default())
                .scheme_binding = Some(value);
        } else {
            let invalid_prefix = || {
                plan_datafusion_err!(
                    "{label} binding requires a scheme or a credential-free URL prefix with a valid object key"
                )
            };
            let url = Url::parse(prefix_or_url).map_err(|_| invalid_prefix())?;
            let prefix = ScopedPrefix {
                authority: url.authority().to_owned(),
                path: binding_path(&url).ok_or_else(invalid_prefix)?,
            };
            Arc::make_mut(self.schemes.entry(url.scheme().to_owned()).or_default())
                .prefixes
                .insert(prefix, value);
        }
        Ok(())
    }
}

impl<T> StorageBindings<T> {
    pub(crate) fn is_empty(&self) -> bool {
        self.schemes.is_empty()
    }

    pub(crate) fn resolve(&self, url: &Url) -> Option<(&str, &T)> {
        self.schemes.get(url.scheme())?.resolve(url)
    }
}

#[derive(Clone)]
struct SchemeBindings<T> {
    scheme_binding: Option<T>,
    prefixes: HashMap<ScopedPrefix, T>,
}

impl<T> Default for SchemeBindings<T> {
    fn default() -> Self {
        Self {
            scheme_binding: None,
            prefixes: HashMap::new(),
        }
    }
}

#[derive(Clone, Hash, PartialEq, Eq)]
struct ScopedPrefix {
    authority: String,
    path: Path,
}

impl<T> SchemeBindings<T> {
    fn resolve(&self, url: &Url) -> Option<(&str, &T)> {
        let path = binding_path(url)?;
        self.prefixes
            .iter()
            .filter(|(prefix, _)| {
                prefix.authority == url.authority() && path.prefix_matches(&prefix.path)
            })
            .max_by_key(|(prefix, _)| prefix.path.as_ref().len())
            .map(|(prefix, store)| (prefix.path.as_ref(), store))
            .or_else(|| self.scheme_binding.as_ref().map(|store| ("", store)))
    }
}

fn binding_path(url: &Url) -> Option<Path> {
    if url.cannot_be_a_base()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return None;
    }
    Path::from_url_path(url.path()).ok()
}

struct LanceStoreProvider {
    stores: Arc<SchemeBindings<Store>>,
    fallback: Option<Arc<dyn ObjectStoreProvider>>,
}

impl fmt::Debug for LanceStoreProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LanceStoreProvider").finish_non_exhaustive()
    }
}

impl LanceStoreProvider {
    fn bound_cache_prefix(&self, url: &Url) -> Option<String> {
        let (path, _) = self.stores.resolve(url)?;
        // Lance caches stores by this key, including stores for additional dataset bases.
        Some(format!(
            "lake:{}://{}/{path}",
            url.scheme(),
            url.authority()
        ))
    }

    fn fallback(&self, url: &Url) -> lance::Result<&dyn ObjectStoreProvider> {
        self.fallback.as_deref().ok_or_else(|| {
            lance::Error::invalid_input(format!(
                "No Lake object store is registered for scheme {:?} and the requested URL prefix",
                url.scheme()
            ))
        })
    }
}

#[async_trait]
impl ObjectStoreProvider for LanceStoreProvider {
    async fn new_store(
        &self,
        url: Url,
        params: &ObjectStoreParams,
    ) -> lance::Result<LanceObjectStore> {
        let Some((_, store)) = self.stores.resolve(&url) else {
            return self.fallback(&url)?.new_store(url, params).await;
        };
        let options =
            StorageOptions::new(params.storage_options().cloned().unwrap_or_default());
        LanceObjectStore::try_new(
            Arc::clone(store),
            url,
            params.block_size,
            None,
            params.use_constant_size_upload_parts,
            params.list_is_lexically_ordered.unwrap_or_default(),
            DEFAULT_CLOUD_IO_PARALLELISM,
            options.download_retry_count(),
            params.storage_options(),
        )
    }

    fn extract_path(&self, url: &Url) -> lance::Result<Path> {
        if self.stores.resolve(url).is_some() {
            Path::from_url_path(url.path()).map_err(|error| {
                lance::Error::invalid_input(format!("Invalid Lake object key: {error}"))
            })
        } else {
            self.fallback(url)?.extract_path(url)
        }
    }

    fn calculate_object_store_prefix(
        &self,
        url: &Url,
        storage_options: Option<&HashMap<String, String>>,
    ) -> lance::Result<String> {
        match self.bound_cache_prefix(url) {
            Some(prefix) => Ok(prefix),
            None => self
                .fallback(url)?
                .calculate_object_store_prefix(url, storage_options),
        }
    }

    fn calculate_object_store_prefix_for_match(
        &self,
        url: &Url,
        storage_options: Option<&HashMap<String, String>>,
    ) -> lance::Result<Option<String>> {
        if let Some(prefix) = self.bound_cache_prefix(url) {
            return Ok(Some(prefix));
        }
        match &self.fallback {
            Some(provider) => {
                provider.calculate_object_store_prefix_for_match(url, storage_options)
            }
            None => Ok(None),
        }
    }
}
