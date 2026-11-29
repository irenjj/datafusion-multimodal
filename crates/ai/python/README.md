<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# Arrow IPC inference sidecar

`ArrowIpcBackend` is available on Unix with the Rust `runtime` feature. Start the CPU echo sidecar with Python 3.10 or newer and `pyarrow`, using a socket in a directory accessible only to the intended local processes.

```sh
socket_dir=$(mktemp -d)
python3 -B crates/ai/python/gpu_sidecar.py "$socket_dir/ai.sock"
```

Register the backend in the AI session's provider registry and select `"provider":"gpu"` in SQL options.

```rust
use std::sync::Arc;
use datafusion_ai::llm::{ArrowIpcBackend, ArrowIpcConfig};
use datafusion_ai::{llm_provider_registry, session_context_with_ai};

let context = session_context_with_ai();
let registry = llm_provider_registry(&context.state()).expect("AI provider registry");
let backend = ArrowIpcBackend::try_new(ArrowIpcConfig::new(socket_path))?;
registry.register_with_limit("gpu", Arc::new(backend), 4)?;
```

```sql
SELECT llm('hello', 'echo', '{"provider":"gpu"}');
SELECT embed('hello', 'echo', '{"provider":"gpu","dimension":1024}');
SELECT rerank('needle', 'needle in text', 'echo', '{"provider":"gpu"}');
```

The sidecar is a long-lived process. The client uses a fresh socket per attempt and keeps its write half open while awaiting a reply. Dropping the SQL stream closes the socket and returns the executor's concurrency permits. The sidecar cancels its pending inference coroutine when it observes the disconnect.

Completions and text-only embeddings use one row per attempt by default, so each SQL envelope describes that row. A caller that overrides `batch_size` for these interfaces shares the existing request-wide error behavior across its rows. Rerank and multimodal embedding carry individual row errors in a batch.

## Wire format

`df-ai-ipc-v1` uses an 18-byte header in network byte order (`!8sHII`).

| Offset | Type    | Value                                     |
| ------ | ------- | ----------------------------------------- |
| 0      | 8 bytes | ASCII `DF-AIIPC`                          |
| 8      | UInt16  | Version `1`                               |
| 10     | UInt32  | Metadata length in bytes, zero on replies |
| 14     | UInt32  | Arrow stream length in bytes              |

A request carries UTF-8 JSON metadata followed by the Arrow stream. A reply carries the Arrow stream immediately after the header. Both streams use Arrow continuation markers and an explicit end marker. The format uses uncompressed record batches and fixed schemas without dictionaries. Both peers validate the header before buffering the payload. Arrow frames default to 64 MiB per direction and can be configured up to 256 MiB on each peer. The metadata limit is 1 MiB. The Rust transport deadline defaults to 30 seconds across connect, write, and read. The SQL attempt timeout and the sidecar deadline also apply.

Request metadata has five fields.

| Field             | Value                                                                                              |
| ----------------- | -------------------------------------------------------------------------------------------------- |
| `task_kind`       | `chat`, `vision`, `embed`, or `rerank`                                                             |
| `model`           | Provider model identifier                                                                          |
| `options_json`    | Object containing inference options. The executor handles scheduling, retry, and media resolution. |
| `response_schema` | JSON Schema object for structured completions, or null                                             |
| `request_id`      | String identifying the transport attempt                                                           |

The options object carries `dimension`, `system_message`, `temperature`, `max_tokens`, `top_p`, `stop`, `schema_mode`, and `extra_body`. Unset optional values are null. The echo model returns prompts unchanged. For structured completions, use a prompt containing a JSON value that matches the requested schema.

The request uses the following Arrow field order.

| Field       | Arrow type                    | Nullable |
| ----------- | ----------------------------- | -------- |
| `row_id`    | UInt32                        | No       |
| `prompt`    | Utf8                          | No       |
| `candidate` | Utf8                          | Yes      |
| `media`     | List of non-null Struct items | No       |

Each media struct has `bytes: Binary`, `mime_type: Utf8`, and `uri: Utf8?`. The Rust executor passes resolved media without a source URI, so it sends null in that field. MIME type comes from the resolver, signature detection, or `application/octet-stream`. Media order is preserved. For media-only embedding, `prompt` is empty. For rerank, `prompt` holds the common query and `candidate` is null for media documents.

The response uses the following Arrow field order.

| Field           | Arrow type                                          | Nullable |
| --------------- | --------------------------------------------------- | -------- |
| `row_id`        | UInt32                                              | No       |
| `text`          | Utf8                                                | Yes      |
| `embedding`     | FixedSizeList of non-null Float32 items, length `D` | Yes      |
| `score`         | Float32                                             | Yes      |
| `error_code`    | Utf8                                                | Yes      |
| `error_message` | Utf8                                                | Yes      |
| `input_tokens`  | UInt64                                              | Yes      |
| `output_tokens` | UInt64                                              | Yes      |

List child fields are named `item`. For embed, `D` is `options_json.dimension`. For all other tasks `D` is zero and the embedding column contains nulls. Each response covers IDs 0 through the request row count minus one exactly once, in any order and across any number of record batches. The backend restores request order. When usage is reported, both token counts are present in the row and summed across the response.

Use existing `ErrorCode` strings for failed rows, such as `RATE_LIMITED` or `SCHEMA_MISMATCH`. `TIMEOUT` maps to the same transient class as HTTP timeouts. Leave the error fields null for successful rows. Invalid frames or row IDs fail the whole attempt. Sidecar diagnostics are normalized and filtered for URLs and socket path details before reaching SQL.

## Ray GPU actor integration

Initialize the model in the Ray actor and keep the socket listener in that same process. Implement the asynchronous `infer_batch(meta, table)` hook and return a `pyarrow.Table` built with `response_schema(D)`. Keep its `row_id` values from the input and report individual inference failures as response rows.

```python
import ray

from gpu_sidecar import ArrowIpcGpuServer


class ModelSidecar(ArrowIpcGpuServer):
    def __init__(self, model):
        super().__init__()
        self.model = model

    async def infer_batch(self, meta, table):
        inputs = []
        for row_id, prompt, parts in zip(table["row_id"], table["prompt"], table["media"]):
            items = parts.values
            media = [
                (mime.as_py(), memoryview(data.as_buffer()).cast("B"))
                for mime, data in zip(items.field("mime_type"), items.field("bytes"))
            ]
            inputs.append((row_id.as_py(), prompt.as_py(), media))
        # The application adapter consumes the raw JPEG or MP4 buffers and
        # returns the typed response table with the original row IDs.
        return await self.model.infer_arrow(meta, inputs, table["candidate"])


@ray.remote(num_gpus=1)
class GpuActor:
    def __init__(self, model_factory):
        self.sidecar = ModelSidecar(model_factory())

    async def serve(self, socket_path):
        async with self.sidecar.listen(socket_path) as listener:
            await listener.serve_forever()
```

The adapter can pass the memoryviews through to byte-oriented preprocessing for vLLM or Qwen-VL-Embedding. Decode to the image or video representation required by the selected model interface at that boundary, and propagate coroutine cancellation to the model runtime. Ray and the model runtime are supplied by the application.

Run the sidecar tests with `python3 -B -m unittest discover -s crates/ai/python -v`. The Rust SQL integration tests start the sidecar using the `python3` on `PATH` and skip when `python3` or `pyarrow.ipc` is unavailable.
