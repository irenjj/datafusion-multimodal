<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# Business UDF sidecar

Build `dist-worker` with the `business-udf` feature. Add `lake` for Lance or Paimon and the existing AI features for AI inference. Business SQL functions are available in sessions with `DF_DIST_BUSINESS_UDF_CONFIG` set to an absolute manifest path. Supply the node-local path to the coordinator and workers through their existing environment bindings. The sidecar needs Python 3.10 or newer and PyArrow.

Use an operator-owned socket directory with no group or other write access. Put each approved Python artifact in an operator-owned artifact directory as `<sha256>.py`, where the digest is the SHA-256 of the exact file bytes. Configure the manifest as follows, replacing the example digest and socket path.

```json
{
  "socket_path": "/run/user/1000/business-udf/udf.sock",
  "max_rows": 128,
  "max_frame_bytes": 4194304,
  "timeout_ms": 10000,
  "max_concurrent_requests": 2,
  "functions": [
    {
      "name": "add_pair",
      "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
      "input_types": ["int64", "int64"],
      "return_type": "int64"
    }
  ]
}
```

The example implementation has one vectorized entry point. It receives the typed nullable arguments as `arg0`, `arg1`, and so on. Return one Arrow array with one value per input row in the same order. The implementation defines handling of NULL arguments and may return NULL.

```python
import pyarrow.compute as pc


def evaluate(batch):
    return pc.add(batch.column(0), batch.column(1))
```

```sh
python3 -B crates/ai/python/business_sidecar.py /path/to/manifest.json /path/to/artifacts
```

The sidecar verifies each source digest at startup and verifies the bytes again before first execution in a new child. A job carries the registered SQL name, source SHA-256, and signature digest. The coordinator, worker, and sidecar must agree on the function contract. Keep the Python runtime and imported dependencies pinned in the deployed sidecar environment as well. The digest verifies the named source file. Code in that file executes with the sidecar account's privileges. Restrict the manifest, artifact directory, and socket to trusted operators and worker processes. The sidecar creates a 0600 socket and refuses to replace an existing path.

Register deterministic functions without external side effects. Task retry or speculation can reevaluate a batch. Missing sockets, interrupted transports and deadlines are retryable through the worker's configured attempt limit. A permanent error aborts the query before the failed stage or final result can be published. A dropped stream closes the socket. A disconnect or timeout discards the affected child, including a child executing synchronous Python code. Other children remain available.

The v1 socket protocol uses the existing 18-byte length-prefix format with the `DF-UDFIP` discriminator. Each request carries bounded JSON metadata and one uncompressed Arrow record batch. Replies carry the requested digests and status, followed by an Arrow batch on success. The Rust worker checks exact schema, batch count, row count and `row_id` order. The IPC budget is enforced before reading the announced frame, during encoding and independently at each peer. One row that exceeds the budget fails. The worker subdivides larger input batches. Supported manifest types are `boolean`, `int32`, `int64`, `uint32`, `uint64`, `float32`, `float64`, `utf8`, `large_utf8`, `binary`, and `large_binary`.

On eligible Lance scans, cheap filter conjuncts run before the UDF. The scan projects scalar fields and the pinned dataset's internal row ID. The worker reads ordinary Binary or LargeBinary columns for the surviving row IDs and verifies their alignment. The SQL-visible schema hides the row ID. The rewrite applies to a direct unordered Lance scan with simple intervening filters that do not depend on the deferred binary columns. Other plan shapes use the original input read path. Set `"late_materialize": false` in the coordinator manifest to compare the original input read path. Arrow IPC byte caps apply to the wire batches. Storage pages, Lance take buffers and plugin allocations add memory outside the IPC frame limit.

## Local replay

```sh
python3 -B -m unittest discover -s crates/ai/python -v
DIST_BUSINESS_UDF_TEST_BINARY=/path/to/dist-worker \
  python3 -B -m unittest discover -s crates/dist/python -p test_business_udf_e2e.py -v
```

Set `DIST_BUSINESS_UDF_SCAN_RESIDUAL=1` for the integrated worker that includes scalar scan compatibility. This enables the historical `empty_navigation(proto_fusion_sdmap)` SQL and the Lance residual-filter variant on a synthetic fixture. The fixture's function checks a marker byte and its oracle covers the fixture rows. Navigation protobuf semantics and backend publication contracts require the historical implementation and oracle.
