// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::num::NonZeroUsize;

use arrow::datatypes::{DataType, Field, Fields, Schema};
use datafusion_common::{Result, not_impl_err, plan_datafusion_err, plan_err};
use lance::blob::{BlobFieldOptions, blob_field_with_options};
use lance::dataset::transaction::Operation;
use lance_core::datatypes::Schema as LanceSchema;
use lance_file::version::ConcreteFileVersion;
use lance_table::feature_flags::{ensure_can_write_manifest, managed_blobs_enabled};
use lance_table::transaction::resolve_arrow_field_ids;
use lance_table_runtime::blob::thresholds::{
    DEDICATED_THRESHOLD, blob_dedicated_threshold_from_metadata,
    blob_inline_threshold_from_metadata,
};
use lance_table_runtime::write::writes_blob_v2;
use lance_table_runtime::{Table, TableBuilder};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use url::Url;

use crate::backfill::BackfillRuntime;
use crate::lance_table::{lance_scan_error, manifest_identity};
use crate::stores::dataset_url;

const PLAN_VERSION: u8 = 1;
const BLOB_MARKER: &str = "lance-encoding:blob";

/// How the coordinator publishes the selected fragments.
///
/// # Public Only for Internal Use
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LanceWriteMode {
    /// Create version 1 at a destination without a manifest.
    Create,
    /// Add fragments to the pinned table without changing its schema.
    Append,
    /// Replace the pinned table's schema and fragments in a new version.
    Overwrite,
}

/// Partition layout and Blob v2 settings for a Lance write.
///
/// # Public Only for Internal Use
#[doc(hidden)]
#[derive(Debug, Clone, Default)]
pub struct LanceWriteOptions {
    /// Expected physical rows by partition. A zero-row partition still returns a receipt.
    pub partition_rows: BTreeMap<u32, u32>,
    /// Top-level Binary or LargeBinary columns to encode as Blob v2.
    pub blob_columns: Vec<String>,
    /// New columns default to zero inline bytes. Append inherits the existing threshold.
    pub blob_inline_size_threshold: Option<usize>,
    /// New columns default to 4 MiB. Append inherits the existing threshold.
    pub blob_dedicated_size_threshold: Option<NonZeroUsize>,
}

/// Serializable destination, schemas and partition layout, without storage settings.
///
/// # Public Only for Internal Use
#[doc(hidden)]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LanceWritePlan {
    /// SHA-256 of the payload with JSON object keys sorted recursively.
    pub plan_fingerprint: String,
    pub(super) payload: PlanPayload,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct PlanPayload {
    version: u8,
    dataset_uri: String,
    pub(super) mode: LanceWriteMode,
    pub(super) baseline_version: u64,
    manifest_identity: Option<String>,
    file_version: String,
    #[serde(with = "schema_wire")]
    pub(super) input_schema: Schema,
    #[serde(with = "schema_wire")]
    pub(super) target_schema: Schema,
    pub(super) blob_columns: BTreeSet<String>,
    pub(super) partition_rows: BTreeMap<u32, u32>,
}

impl LanceWritePlan {
    /// The pinned version, or zero when creating a table.
    ///
    /// # Public Only for Internal Use
    #[doc(hidden)]
    pub fn baseline_version(&self) -> u64 {
        self.payload.baseline_version
    }

    pub(super) fn validate(&self) -> Result<Url> {
        if self.payload.version != PLAN_VERSION {
            return plan_err!(
                "Unsupported Lance write plan version {}",
                self.payload.version
            );
        }
        let create = self.payload.mode == LanceWriteMode::Create;
        if create != (self.baseline_version() == 0)
            || create != self.payload.manifest_identity.is_none()
        {
            return plan_err!("Invalid Lance write baseline for the planned mode");
        }
        if self.plan_fingerprint != fingerprint(&self.payload)? {
            return plan_err!("Lance write plan fingerprint does not match its payload");
        }
        write_url(&self.payload.dataset_uri)
    }

    pub(super) fn file_version(&self) -> Result<ConcreteFileVersion> {
        ConcreteFileVersion::from_manifest_string(&self.payload.file_version)
            .map_err(lance_scan_error)
    }

    pub(super) fn check_baseline(&self, table: &Table) -> Result<()> {
        if table.version_id() != self.baseline_version()
            || self.payload.manifest_identity.as_deref()
                != Some(&manifest_identity(table.manifest()))
        {
            return plan_err!("Lance manifest identity differs from the write baseline");
        }
        Ok(())
    }

    pub(super) async fn open_baseline(
        &self,
        builder: &TableBuilder,
    ) -> Result<Option<Table>> {
        if self.payload.mode == LanceWriteMode::Create {
            return Ok(None);
        }
        let table = builder
            .clone()
            .with_version(self.baseline_version())
            .load()
            .await
            .map_err(lance_scan_error)?;
        self.check_baseline(&table)?;
        Ok(Some(table))
    }

    pub(super) fn lance_schema(&self, baseline: Option<&Table>) -> Result<LanceSchema> {
        if self.payload.mode == LanceWriteMode::Append {
            let table = baseline.ok_or_else(|| {
                plan_datafusion_err!("Lance append baseline is missing")
            })?;
            if Schema::from(table.schema()) != self.payload.target_schema {
                return plan_err!("Lance write schema differs from the append baseline");
            }
            return Ok(table.schema().clone());
        }
        let schema = LanceSchema::try_from(&self.payload.target_schema)
            .map_err(lance_scan_error)?;
        let mut operation = Operation::Overwrite {
            schema,
            fragments: vec![],
            config_upsert_values: None,
            initial_bases: None,
        };
        resolve_arrow_field_ids(baseline.map(Table::manifest), &mut operation)
            .map_err(lance_scan_error)?;
        let Operation::Overwrite { schema, .. } = operation else {
            unreachable!("Lance field ID resolution preserves the Overwrite operation");
        };
        Ok(schema)
    }
}

pub(super) async fn prepare(
    uri: &str,
    schema: &Schema,
    mode: LanceWriteMode,
    options: &LanceWriteOptions,
    runtime: BackfillRuntime<'_>,
) -> Result<LanceWritePlan> {
    let uri = write_url(uri)?;
    validate_fields(schema.fields(), true)?;
    let blobs = declared_blobs(schema, &options.blob_columns)?;

    let baseline = open_latest(runtime.lance_builder(&uri)).await?;
    match (mode, &baseline) {
        (LanceWriteMode::Create, Some(_)) => {
            return plan_err!("Lance write target already exists");
        }
        (LanceWriteMode::Append | LanceWriteMode::Overwrite, None) => {
            return plan_err!("Lance write target has no baseline manifest");
        }
        (_, Some(table)) => {
            ensure_can_write_manifest(table.manifest()).map_err(lance_scan_error)?
        }
        _ => {}
    }
    let append = baseline.as_ref().filter(|_| mode == LanceWriteMode::Append);
    let file_version = append.map_or(ConcreteFileVersion::V2_2, |table| {
        table.manifest().data_storage_format.lance_file_format()
    });
    if !blobs.is_empty() && !writes_blob_v2(file_version) {
        return plan_err!(
            "Lance Blob v2 requires an append baseline with storage version 2.2 or later"
        );
    }

    let mut fields = Vec::with_capacity(schema.fields().len());
    for field in schema.fields() {
        let mut metadata = field.metadata().clone();
        metadata.remove(BLOB_MARKER);
        let field = if blobs.contains(field.name()) {
            let blob = blob_field_with_options(
                field.name(),
                field.is_nullable(),
                blob_options(options, append, field.name())?,
            );
            metadata.extend(blob.metadata().clone());
            blob
        } else {
            field.as_ref().clone()
        };
        fields.push(field.with_metadata(metadata));
    }
    let target = Schema::new_with_metadata(fields, schema.metadata().clone());
    let lance_target = LanceSchema::try_from(&target).map_err(lance_scan_error)?;
    lance_target.validate_writable().map_err(lance_scan_error)?;
    if managed_blobs_enabled(&lance_target).map_err(lance_scan_error)? {
        return not_impl_err!(
            "Lance distributed writes require ordinary Blob v2 sidecars"
        );
    }
    let target_schema = match append {
        Some(table) => append_schema(&target, &blobs, table)?,
        None => target,
    };

    let payload = PlanPayload {
        version: PLAN_VERSION,
        dataset_uri: uri.into(),
        mode,
        baseline_version: baseline.as_ref().map_or(0, Table::version_id),
        manifest_identity: baseline.as_ref().map(|t| manifest_identity(t.manifest())),
        file_version: file_version.to_manifest_string().to_owned(),
        input_schema: schema.clone(),
        target_schema,
        blob_columns: blobs,
        partition_rows: options.partition_rows.clone(),
    };
    let plan = LanceWritePlan {
        plan_fingerprint: fingerprint(&payload)?,
        payload,
    };
    plan.lance_schema(baseline.as_ref())?;
    Ok(plan)
}

fn declared_blobs(schema: &Schema, explicit: &[String]) -> Result<BTreeSet<String>> {
    let mut blobs = BTreeSet::new();
    for column in explicit {
        if !blobs.insert(column.clone()) {
            return plan_err!("Duplicate Lance Blob v2 declaration for {column:?}");
        }
        if schema.field_with_name(column).is_err() {
            return plan_err!("Lance Blob v2 column {column:?} does not exist");
        }
    }
    for field in schema.fields() {
        match field.metadata().get(BLOB_MARKER).map(String::as_str) {
            Some("true") => {
                blobs.insert(field.name().clone());
            }
            Some("false") if blobs.contains(field.name()) => {
                return plan_err!(
                    "Conflicting Lance Blob v2 declarations for {:?}",
                    field.name()
                );
            }
            None | Some("false") => {}
            Some(_) => {
                return plan_err!(
                    "Expected true or false for {BLOB_MARKER} on {:?}",
                    field.name()
                );
            }
        }
        if blobs.contains(field.name())
            && !matches!(field.data_type(), DataType::Binary | DataType::LargeBinary)
        {
            return plan_err!(
                "Lance Blob v2 column {:?} requires Binary or LargeBinary",
                field.name()
            );
        }
    }
    Ok(blobs)
}

fn blob_options(
    options: &LanceWriteOptions,
    append: Option<&Table>,
    column: &str,
) -> Result<BlobFieldOptions> {
    let mut inline = options.blob_inline_size_threshold.unwrap_or(0);
    let mut dedicated = options
        .blob_dedicated_size_threshold
        .map_or(DEDICATED_THRESHOLD, NonZeroUsize::get);
    if let Some(table) = append {
        let field = table
            .schema()
            .fields
            .iter()
            .find(|f| f.name == column)
            .ok_or_else(|| {
                plan_datafusion_err!("Missing Lance Blob v2 baseline column {column:?}")
            })?;
        if !field.is_blob_v2() {
            return plan_err!("Lance append column {column:?} is not stored as Blob v2");
        }
        inline = blob_inline_threshold_from_metadata(&field.metadata, column)
            .map_err(lance_scan_error)?;
        dedicated = blob_dedicated_threshold_from_metadata(&field.metadata, column)
            .map_err(lance_scan_error)?;
        if options
            .blob_inline_size_threshold
            .is_some_and(|size| size != inline)
            || options
                .blob_dedicated_size_threshold
                .is_some_and(|size| size.get() != dedicated)
        {
            return plan_err!(
                "Lance append cannot change Blob v2 thresholds for {column:?}"
            );
        }
    }
    let dedicated = NonZeroUsize::new(dedicated).ok_or_else(|| {
        plan_datafusion_err!("Lance Blob v2 dedicated threshold must be positive")
    })?;
    Ok(BlobFieldOptions::default()
        .with_inline_size_threshold(inline)
        .with_dedicated_size_threshold(dedicated))
}

fn append_schema(
    input: &Schema,
    blobs: &BTreeSet<String>,
    table: &Table,
) -> Result<Schema> {
    if table.manifest().has_managed_blobs() {
        return not_impl_err!(
            "Lance distributed append requires ordinary Blob v2 sidecars"
        );
    }
    let existing = Schema::from(table.schema());
    if existing.fields().len() != input.fields().len() {
        return plan_err!("Lance append must supply every column of the baseline schema");
    }
    for (field, lance) in existing.fields().iter().zip(&table.schema().fields) {
        let column = input.field_with_name(field.name()).map_err(|_| {
            plan_datafusion_err!(
                "Lance append is missing baseline column {:?}",
                field.name()
            )
        })?;
        if field.data_type() != column.data_type()
            || (!field.is_nullable() && column.is_nullable())
            || lance.is_blob() != blobs.contains(field.name())
        {
            return plan_err!(
                "Lance append column {:?} differs from the baseline schema",
                field.name()
            );
        }
    }
    Ok(existing)
}

fn validate_fields(fields: &Fields, root: bool) -> Result<()> {
    if fields.is_empty() {
        return plan_err!("Lance write requires a nonempty schema and nonempty structs");
    }
    let mut names = HashSet::new();
    for field in fields {
        if field.name().trim().is_empty() || !names.insert(field.name()) {
            return plan_err!(
                "Invalid or duplicate Lance write field {:?}",
                field.name()
            );
        }
        validate_field(field, root)?;
    }
    Ok(())
}

fn validate_field(field: &Field, root: bool) -> Result<()> {
    if field.extension_type_name().is_some() || field.extension_type_metadata().is_some()
    {
        return not_impl_err!(
            "Unsupported Lance write extension on field {:?}",
            field.name()
        );
    }
    if field.metadata().keys().any(|key| {
        key.starts_with("lance-schema:")
            || (key.starts_with("lance-encoding:") && !(root && key == BLOB_MARKER))
    }) {
        return plan_err!(
            "Unsupported Lance write encoding or key metadata on field {:?}",
            field.name()
        );
    }
    match field.data_type() {
        DataType::Struct(fields) => validate_fields(fields, false),
        DataType::List(item) | DataType::LargeList(item) => validate_field(item, false),
        DataType::FixedSizeList(item, dim)
            if *dim > 0 && item.data_type() == &DataType::Float32 =>
        {
            validate_field(item, false)
        }
        DataType::FixedSizeBinary(size) if *size > 0 => Ok(()),
        DataType::Boolean
        | DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Float32
        | DataType::Float64
        | DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Binary
        | DataType::LargeBinary => Ok(()),
        data_type => not_impl_err!("Unsupported Lance write Arrow type {data_type}"),
    }
}

fn write_url(uri: &str) -> Result<Url> {
    dataset_url(uri, "Lance write")
}

pub(super) async fn open_latest(builder: TableBuilder) -> Result<Option<Table>> {
    match builder.load().await {
        Ok(table) => Ok(Some(table)),
        Err(lance::Error::DatasetNotFound { .. }) => Ok(None),
        Err(error) => Err(lance_scan_error(error)),
    }
}

pub(super) fn fingerprint(payload: &impl Serialize) -> Result<String> {
    let error = |e| plan_datafusion_err!("Cannot encode Lance write fingerprint: {e}");
    let mut canonical = serde_json::to_value(payload).map_err(error)?;
    canonical.sort_all_objects();
    let bytes = serde_json::to_vec(&canonical).map_err(error)?;
    Ok(hex::encode(Sha256::digest(bytes)))
}

mod schema_wire {
    use arrow::datatypes::Schema;
    use arrow::ipc::{
        convert::{IpcSchemaEncoder, try_fb_to_schema},
        root_as_schema,
    };
    use base64::{Engine, engine::general_purpose::STANDARD};
    use serde::{Deserialize, Deserializer, Serializer, de::Error};

    pub(super) fn serialize<S: Serializer>(
        schema: &Schema,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let ipc = IpcSchemaEncoder::new().schema_to_fb(schema);
        serializer.serialize_str(&STANDARD.encode(ipc.finished_data()))
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Schema, D::Error> {
        let encoded = String::deserialize(deserializer)?;
        let bytes = STANDARD.decode(encoded).map_err(D::Error::custom)?;
        let schema = root_as_schema(&bytes).map_err(D::Error::custom)?;
        try_fb_to_schema(schema).map_err(D::Error::custom)
    }
}
