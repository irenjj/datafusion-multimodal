// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Opt-in scalar business functions backed by a trusted local Arrow IPC service.

mod codec;
mod exec;
#[cfg(feature = "lake")]
mod late_read;
mod planner;
mod transport;

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::os::unix::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use datafusion::arrow::datatypes::DataType;
use datafusion::common::{DataFusionError, Result, plan_datafusion_err, plan_err};
use datafusion::execution::{FunctionRegistry, SessionStateBuilder, TaskContext};
use datafusion::logical_expr::{
    ColumnarValue, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility,
    async_udf::{AsyncScalarUDF, AsyncScalarUDFImpl},
};
use datafusion::prelude::SessionContext;
use datafusion_ai::ipc_transport::MAX_FRAME_BYTES;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::sync::Semaphore;

use crate::DistCodecs;

const MAX_FUNCTIONS: usize = 128;
const MAX_ARGUMENTS: usize = 16;
const MAX_MANIFEST_BYTES: usize = 1 << 20;

/// Node-local configuration. Keep the manifest and socket directory under the
/// deployment operator's control. The plan carries only the function contract.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    socket_path: PathBuf,
    max_rows: usize,
    max_frame_bytes: usize,
    timeout_ms: u32,
    max_concurrent_requests: usize,
    #[cfg_attr(not(feature = "lake"), expect(dead_code))]
    #[serde(default = "default_late_materialize")]
    late_materialize: bool,
    functions: Vec<Definition>,
}

fn default_late_materialize() -> bool {
    true
}

#[derive(Debug, Deserialize, Serialize, PartialEq, Eq, Hash)]
#[serde(deny_unknown_fields)]
struct Definition {
    name: String,
    sha256: String,
    input_types: Vec<ValueType>,
    return_type: ValueType,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
enum ValueType {
    Boolean,
    Int32,
    Int64,
    Uint32,
    Uint64,
    Float32,
    Float64,
    Utf8,
    LargeUtf8,
    Binary,
    LargeBinary,
}

impl ValueType {
    fn sql_input_type(self) -> DataType {
        // DataFusion reads Parquet strings and bytes as views. Accept both
        // offset widths without narrowing an entire input batch before budget checks.
        match self {
            Self::Binary | Self::LargeBinary => DataType::BinaryView,
            Self::Utf8 | Self::LargeUtf8 => DataType::Utf8View,
            other => other.into(),
        }
    }
}

impl From<ValueType> for DataType {
    fn from(data_type: ValueType) -> Self {
        match data_type {
            ValueType::Boolean => Self::Boolean,
            ValueType::Int32 => Self::Int32,
            ValueType::Int64 => Self::Int64,
            ValueType::Uint32 => Self::UInt32,
            ValueType::Uint64 => Self::UInt64,
            ValueType::Float32 => Self::Float32,
            ValueType::Float64 => Self::Float64,
            ValueType::Utf8 => Self::Utf8,
            ValueType::LargeUtf8 => Self::LargeUtf8,
            ValueType::Binary => Self::Binary,
            ValueType::LargeBinary => Self::LargeBinary,
        }
    }
}

#[derive(Debug)]
struct Function {
    definition: Definition,
    contract_sha256: String,
    signature: Signature,
}

impl Function {
    fn scalar(self: &Arc<Self>) -> ScalarUDF {
        AsyncScalarUDF::new(Arc::clone(self) as Arc<dyn AsyncScalarUDFImpl>)
            .into_scalar_udf()
    }
}

impl PartialEq for Function {
    fn eq(&self, other: &Self) -> bool {
        self.definition == other.definition
    }
}

impl Eq for Function {}

impl Hash for Function {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.definition.hash(state);
    }
}

impl ScalarUDFImpl for Function {
    fn name(&self) -> &str {
        &self.definition.name
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _: &[DataType]) -> Result<DataType> {
        Ok(self.definition.return_type.into())
    }

    fn invoke_with_args(&self, _: ScalarFunctionArgs) -> Result<ColumnarValue> {
        Err(permanent(
            "Business UDF requires its asynchronous execution operator",
        ))
    }
}

#[async_trait]
impl AsyncScalarUDFImpl for Function {
    async fn invoke_async_with_args(
        &self,
        _: ScalarFunctionArgs,
    ) -> Result<ColumnarValue> {
        // The physical optimizer replaces the native async node to bind worker-local
        // settings and to stream row- and byte-bounded output batches.
        Err(permanent(
            "Business UDF requires its asynchronous execution operator",
        ))
    }
}

struct Endpoint {
    socket_path: PathBuf,
    max_rows: usize,
    max_frame_bytes: usize,
    timeout: Duration,
    permits: Semaphore,
}

/// SQL function allowlist and worker-local IPC binding.
pub struct BusinessUdfRegistry {
    functions: BTreeMap<String, Arc<Function>>,
    endpoint: Arc<Endpoint>,
    #[cfg(feature = "lake")]
    late_materialize: bool,
}

impl std::fmt::Debug for BusinessUdfRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BusinessUdfRegistry")
            .field("functions", &self.functions.keys())
            .finish_non_exhaustive()
    }
}

impl BusinessUdfRegistry {
    /// Parse the deployment manifest. Each function is explicitly allowlisted.
    pub fn from_json(json: &[u8]) -> Result<Arc<Self>> {
        if json.len() > MAX_MANIFEST_BYTES {
            return plan_err!("Business UDF manifest exceeds 1 MiB");
        }
        let manifest: Manifest = serde_json::from_slice(json)
            .map_err(|_| plan_datafusion_err!("Invalid business UDF manifest"))?;
        if !manifest.socket_path.is_absolute()
            || manifest
                .socket_path
                .as_os_str()
                .as_encoded_bytes()
                .contains(&0)
            || SocketAddr::from_pathname(&manifest.socket_path).is_err()
        {
            return plan_err!("Business UDF requires a valid absolute Unix socket path");
        }
        if !(1..=8192).contains(&manifest.max_rows)
            || !(1024..=MAX_FRAME_BYTES).contains(&manifest.max_frame_bytes)
            || !(1..=64).contains(&manifest.max_concurrent_requests)
            || manifest.timeout_ms == 0
        {
            return plan_err!(
                "Invalid business UDF row, byte, concurrency or time limit"
            );
        }
        if !(1..=MAX_FUNCTIONS).contains(&manifest.functions.len()) {
            return plan_err!(
                "Business UDF manifest requires 1 to {MAX_FUNCTIONS} functions"
            );
        }
        let mut functions = BTreeMap::new();
        for definition in manifest.functions {
            let name = &definition.name;
            if name.len() > 63
                || !name.as_bytes().first().is_some_and(u8::is_ascii_lowercase)
                || !name.bytes().all(|byte| {
                    byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_'
                })
                || definition.sha256.len() != 64
                || !definition
                    .sha256
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
                || !(1..=MAX_ARGUMENTS).contains(&definition.input_types.len())
            {
                return plan_err!("Invalid business UDF name, SHA-256 or argument count");
            }
            if functions.contains_key(name) {
                return plan_err!("Duplicate business UDF name '{name}'");
            }
            let signature = Signature::exact(
                definition
                    .input_types
                    .iter()
                    .copied()
                    .map(ValueType::sql_input_type)
                    .collect(),
                // Keep remote calls out of constant folding and table-provider pushdown.
                Volatility::Volatile,
            );
            let contract_sha256 = hex::encode(Sha256::digest(
                serde_json::to_vec(&definition).map_err(|_| {
                    plan_datafusion_err!("Could not fingerprint business UDF contract")
                })?,
            ));
            functions.insert(
                name.clone(),
                Arc::new(Function {
                    definition,
                    contract_sha256,
                    signature,
                }),
            );
        }
        Ok(Arc::new(Self {
            functions,
            endpoint: Arc::new(Endpoint {
                socket_path: manifest.socket_path,
                max_rows: manifest.max_rows,
                max_frame_bytes: manifest.max_frame_bytes,
                timeout: Duration::from_millis(u64::from(manifest.timeout_ms)),
                permits: Semaphore::new(manifest.max_concurrent_requests),
            }),
            #[cfg(feature = "lake")]
            late_materialize: manifest.late_materialize,
        }))
    }

    /// Install the registry and physical optimizer alongside the builder's other
    /// rules and functions. Reject collisions with built-ins or existing UDFs.
    pub fn build_session(
        self: &Arc<Self>,
        mut builder: SessionStateBuilder,
    ) -> Result<SessionContext> {
        builder
            .config()
            .get_or_insert_with(Default::default)
            .set_extension(Arc::clone(self));
        let ctx = SessionContext::new_with_state(
            builder
                .with_physical_optimizer_rule(Arc::new(planner::PlanBusinessUdfs(
                    Arc::clone(self),
                )))
                .build(),
        );
        let state = ctx.state();
        for name in self.functions.keys() {
            if state.udf(name).is_ok()
                || state.udaf(name).is_ok()
                || state.udwf(name).is_ok()
            {
                return plan_err!(
                    "Business UDF name '{name}' collides with a registered function"
                );
            }
        }
        for function in self.functions.values() {
            ctx.register_udf(function.scalar());
        }
        Ok(ctx)
    }

    fn from_task(ctx: &TaskContext) -> Result<Arc<Self>> {
        ctx.session_config()
            .get_extension()
            .ok_or_else(|| permanent("Business UDF is disabled on this worker"))
    }
}

impl DistCodecs {
    /// Add the business UDF operator without replacing existing codecs.
    pub fn with_business_udfs(mut self) -> Result<Self> {
        self.physical.register(Arc::new(codec::BusinessUdfCodec))?;
        Ok(self)
    }
}

#[derive(Debug)]
struct BusinessUdfError {
    kind: ErrorKind,
    detail: &'static str,
}

#[derive(Clone, Copy, Debug)]
enum ErrorKind {
    Permanent,
    Transport,
}

impl std::error::Error for BusinessUdfError {}

impl std::fmt::Display for BusinessUdfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "business UDF {}: {}",
            match self.kind {
                ErrorKind::Permanent => "rejected",
                ErrorKind::Transport => "transport failure",
            },
            self.detail
        )
    }
}

fn permanent(detail: &'static str) -> DataFusionError {
    DataFusionError::External(Box::new(BusinessUdfError {
        kind: ErrorKind::Permanent,
        detail,
    }))
}

fn transient(detail: &'static str) -> DataFusionError {
    DataFusionError::External(Box::new(BusinessUdfError {
        kind: ErrorKind::Transport,
        detail,
    }))
}

/// Stable worker error code for a sidecar failure.
pub fn worker_error_code(error: &DataFusionError) -> Option<&'static str> {
    let DataFusionError::External(error) = error.find_root() else {
        return None;
    };
    Some(match error.downcast_ref::<BusinessUdfError>()?.kind {
        ErrorKind::Permanent => "BUSINESS_UDF_PERMANENT",
        ErrorKind::Transport => "BUSINESS_UDF_TRANSIENT",
    })
}
