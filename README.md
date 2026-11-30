<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# DataFusion Multimodal

This workspace extends Apache DataFusion with multimodal inference, lake table access, and distributed execution.

- [`datafusion-ai`](crates/ai) defines Arrow contracts for media references, inference results, and row errors. Its `runtime` feature adds chat, vision, embedding, reranking, MP4 clipping, and image transforms. `http` adds an OpenAI-compatible backend. `session` integrates the operators into DataFusion SQL and DataFrame planning.
- [`datafusion-lake`](crates/lake) provides snapshot-pinned Lance and Paimon scans, vector and hybrid search, and Lance column backfill. It binds external storage through DataFusion object stores and carries media as references until a caller needs the bytes. It also supports Paimon S3 storage bindings and distributed Lance writes.
- [`datafusion-dist`](crates/dist) turns eligible DataFusion plans into map-only splits. The worker publishes durable Parquet output and replays failed rows. Its Python driver schedules splits on Ray. With the `lake` feature, the worker also scans Paimon snapshots, backfills Lance columns with local or Ray workers, and builds Lance vector and full-text indexes. Add `s3` for S3 table bindings. See the [distributed worker guide](docs/VERIFICATION.md#distributed-parquet-worker).

## Build and test

```sh
git clone https://github.com/irenjj/datafusion-multimodal.git
cd datafusion-multimodal
git submodule update --init submodules/datafusion
cargo build --locked --workspace --all-features
cargo nextest run --locked --cargo-profile ci --workspace --all-features
cargo test --locked --profile ci --workspace --all-features --doc
```

Only the pinned DataFusion base submodule is needed. Its nested test-data submodules can stay uninitialized. Use the Rust toolchain pinned in `rust-toolchain.toml`. Building with Lance also requires a native toolchain, CMake, `libclang`, `protoc`, and OpenSSL development libraries. The Python driver and its local integration tests use Python 3.10, Ray, and PyArrow.

See [the test index](docs/TEST_INDEX.md) and [verification guide](docs/VERIFICATION.md) for focused checks and worker examples.

## Register AI in a session

Enable the `session` feature on `datafusion-ai`. Build the session state with `SessionStateBuilderAiExt` to make the AI functions available to SQL and DataFrame queries.

```rust
use datafusion::execution::SessionStateBuilder;
use datafusion_ai::{SessionStateBuilderAiExt, llm_provider_registry};

let state = SessionStateBuilder::new()
    .with_default_features()
    .with_ai()
    .build();
assert!(llm_provider_registry(&state).is_some());
```

Pass the state to `SessionContext::new_with_state`. Use `.with_ai_registry(registry)` to supply a registry with your inference providers.

On Unix, register an `ArrowIpcBackend` to send inference batches to a local sidecar over a Unix domain socket. See the [Arrow IPC setup guide](crates/ai/python/README.md).

## License

Licensed under the [Apache License, Version 2.0](LICENSE.txt). See [NOTICE.txt](NOTICE.txt) for attribution. This project is based on Apache DataFusion. It is neither affiliated with nor endorsed by the Apache Software Foundation.
