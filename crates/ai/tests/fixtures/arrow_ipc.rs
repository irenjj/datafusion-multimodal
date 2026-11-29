// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::Arc;
use std::time::Duration;

use arrow::compute::concat_batches;
use arrow::record_batch::RecordBatch;
use datafusion::prelude::SessionContext;
use datafusion_ai::llm::{ArrowIpcBackend, ArrowIpcConfig, LlmProviderRegistry};
use datafusion_ai::{llm_provider_registry, session_context_with_ai};
use datafusion_common::Result;
use tempfile::TempDir;

pub(super) struct Sidecar {
    child: Child,
    pub(super) directory: TempDir,
    socket: PathBuf,
}

impl Sidecar {
    pub(super) async fn start() -> Option<Self> {
        let probe = Command::new("python3")
            .args(["-B", "-c", "import pyarrow.ipc; print(pyarrow.__version__)"])
            .output();
        match probe {
            Err(error) if error.kind() == ErrorKind::NotFound => {
                eprintln!("skipping Arrow IPC SQL test: python3 unavailable");
                return None;
            }
            Ok(probe) if !probe.status.success() => {
                eprintln!("skipping Arrow IPC SQL test: pyarrow.ipc unavailable");
                return None;
            }
            Ok(probe) => {
                eprintln!(
                    "Arrow IPC SQL fixture using pyarrow {}",
                    String::from_utf8_lossy(&probe.stdout).trim()
                );
            }
            Err(error) => panic!("could not probe python3: {error}"),
        }
        let directory = tempfile::tempdir().unwrap();
        let socket = directory.path().join("ai.sock");
        let script = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/arrow_ipc_echo.py");
        let child = Command::new("python3")
            .arg("-B")
            .arg(script)
            .arg(&socket)
            .spawn()
            .unwrap();
        let mut sidecar = Self {
            child,
            directory,
            socket,
        };
        let ready = sidecar.directory.path().join("ready");
        wait_for(|| {
            assert!(
                sidecar.child.try_wait().unwrap().is_none(),
                "Python sidecar exited during startup"
            );
            ready.exists()
        })
        .await;
        Some(sidecar)
    }

    pub(super) fn session(&self) -> Result<(SessionContext, Arc<LlmProviderRegistry>)> {
        let context = session_context_with_ai();
        let registry = llm_provider_registry(&context.state()).unwrap();
        let backend = ArrowIpcBackend::try_new(ArrowIpcConfig::new(&self.socket))?;
        registry.register_with_limit("ipc", Arc::new(backend), 1)?;
        Ok((context, registry))
    }
}

impl Drop for Sidecar {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub(super) async fn wait_for(mut ready: impl FnMut() -> bool) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while !ready() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("timed out waiting for the Arrow IPC fixture or provider slot");
}

pub(super) async fn query(context: &SessionContext, sql: &str) -> Result<RecordBatch> {
    let batches = context.sql(sql).await?.collect().await?;
    Ok(concat_batches(&batches[0].schema(), &batches)?)
}
