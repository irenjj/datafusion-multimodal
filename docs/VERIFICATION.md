<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# Verification

Select every surface touched by the change and use [the test index](TEST_INDEX.md) to identify the tests and fixtures. Run `cargo fmt --all -- --check` and `taplo fmt --check` for every change. The table uses these shell functions for the crate checks.

```bash
lint() { cargo clippy --locked -p "$@" --all-targets -- -D warnings; }
tests() { cargo nextest run --locked --cargo-profile ci -p "$@"; }
```

| Change surface  | PR gate after fmt                                                                                                                                                                                                                              | Nightly or targeted replay                                                                                                                                                                      |
| --------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ai-contract     | `lint datafusion-ai --no-default-features` and `tests datafusion-ai --no-default-features` (includes `--test contract`)                                                                                                                        | `PROPTEST_CASES=4096 PROPTEST_RNG_SEED=2026 cargo test --locked -p datafusion-ai --no-default-features --test contract`. Mutate envelope or schema validation when it changes.                  |
| ai-runtime      | `lint datafusion-ai --no-default-features --features runtime` and `tests datafusion-ai --no-default-features --features runtime`. Covers contract and runtime targets plus LLM unit tests.                                                     | `cargo test --locked --profile ci -p datafusion-ai --no-default-features --features runtime --test runtime` replays worker decode, checkpoint, concurrency, retry and cancellation cases.       |
| ai-http         | `lint datafusion-ai --no-default-features --features runtime,http` and `tests datafusion-ai --no-default-features --features runtime,http`. Loopback tests cover chat, embeddings, vision, and reranking.                                      | [Replay loopback TLS with a custom CA](#ai-custom-ca-loopback).                                                                                                                                 |
| ai-session-http | `cargo nextest run --locked --cargo-profile ci -p datafusion-ai --features session,http --test llm` covers embedding, vision, and reranking through SQL and generated Parquet.                                                                 | [Replay SQL session tests](#ai-session-registration).                                                                                                                                           |
| lake-storage    | `lint datafusion-lake` and `tests datafusion-lake`. Covers pinned Lance and Paimon scans, split replay, scalar pushdown, descriptor-only media projection and bounded resolution.                                                              | Replay `cargo nextest run --locked --cargo-profile ci -p datafusion-lake --test readonly_scan --test split_contract` using generated local fixtures.                                            |
| dist-checkpoint | `lint datafusion-dist --features ai` and `tests datafusion-dist --features ai`. The first durable writer wins. Covers immutable artifacts, `df.ai_error` routing and restart from partial checkpoints.                                         | Run `tests datafusion-dist --all-features` for the combined feature build.                                                                                                                      |
| dist-worker     | `lint datafusion-dist`, `tests datafusion-dist` and `python3 -m unittest discover -s crates/dist/python -v`. Covers stateless and persistent workers, Ray lease recovery, job-wide limits, manifest reads, stage chaining and the offline SDK. | [Run the Parquet worker protocol](#distributed-parquet-worker).                                                                                                                                 |
| lake-retrieval  | `lint datafusion-lake`, `tests datafusion-lake` and `bash crates/lake/tests/check-dependencies.sh`. Covers indexed retrieval, weighted fusion, late reads and dependency isolation.                                                            | `cargo nextest run --locked --cargo-profile ci -p datafusion-lake -E 'test(search::)'` replays the retrieval contract with local fixtures.                                                      |
| dist-plan       | `lint datafusion-dist` and `tests datafusion-dist` (target `dist`). Covers map-only admission, zero-input file scan extensions, versioned operator and file codecs, split fingerprints and metric isolation.                                   | `DIST_FUZZ_CASES=36 DIST_FUZZ_SEED=2026 cargo nextest run --locked --cargo-profile ci -p datafusion-dist --test dist fuzz`. Use `DIST_FUZZ_REPLAY=dataset_seed,case_seed` for one failing case. |
| dist-ai         | `lint datafusion-dist --features ai` and `tests datafusion-dist --features ai`. Covers `LlmExec` transport, worker provider registration, speculation policy and metrics across attempts.                                                      | `cargo nextest run --locked --cargo-profile ci -p datafusion-dist --features ai --test dist ai_codec`.                                                                                          |
| dist-ai-http    | `lint datafusion-dist --features ai-http` and `tests datafusion-dist --features ai-http`. Covers worker HTTP backend selection and keeps reqwest out of the `ai` dependency graph.                                                             | [Compare feature dependencies](#distributed-parquet-worker).                                                                                                                                    |
| dist-runtime    | `lint datafusion-dist` and `tests datafusion-dist`. Covers deterministic worker recovery, attempt fencing and 256 seeded lease sequences.                                                                                                      | [Replay high-sample proptest and both TLC configurations](#distributed-scheduler-replay).                                                                                                       |
| assembly        | `lint datafusion-ai --features session` and `tests datafusion-ai --features session`. Covers fresh and rebuilt sessions. Run `llm` and `ai_assembly` with `session` and again with `session,http` to cover the local HTTP providers.           | `LLM_FUZZ_CASES=1000 LLM_FUZZ_SEED=2026 cargo test --locked -p datafusion-ai --features session --test llm differential_fuzz` replays SQL planning and execution against the row oracle.        |

The crate verifier selects gates for directories changed from the supplied base. AI changes run the contract, runtime with HTTP, and session builds. Lake and dist changes run the all-features crate gates. Run the larger fuzz and fault-injection suites separately. Run focused mutations when a listed decision changes.

For focused mutation testing, run `cargo mutants -p datafusion-ai --no-default-features --file 'crates/ai/src/**/*.rs'` from the root. Substitute the affected package, feature flags and changed source paths for another surface. Retain the mutation outcomes and record the replay command and fixture seed.

## Lake scan contract

The lake providers pin the dataset version or table snapshot at open. Paimon reads the data manifest lists at scan planning or when index requirements need coverage validation at open. Each logical split carries `df.lake.split` v1 in `PartitionedFile.extensions` and leaves `PartitionedFile.range` unset. A split either omits row ranges for full coverage or carries a nonempty list. Replaying a file group consumes that extension at execution. Replay uses the pinned table and scan configuration.

`PaimonReadOnlyTable::open_path` opens a FileIO-readable main-branch table by absolute path or credential-free URI and loads the schema referenced by the selected snapshot.

The `df.lake.scan` v1 template records the pinned snapshot and scan options. Credentials stay in the worker runtime, split assignments and the output schema travel separately, and blob metadata stays in the table. The worker opens the pinned snapshot when it executes its first bound split and reuses that handle for later splits on the same template. Split binding fails closed on unsupported versions, invalid or mismatched table URIs, snapshot mismatches, and split IDs that differ from the SHA-256 of their payloads.

`LakeObjectStores` binds caller-supplied `Arc<dyn ObjectStore>` clients to schemes or credential-free URL prefixes. The longest prefix matching whole path segments within the same authority takes precedence over the scheme binding. The coordinator opens Lance with `LanceReadOnlyTable::open_with_stores`, each worker registers its own bindings through `LakeRuntimeConfig::with_object_stores`, and each backfill stage receives its own store configuration. Dataset URLs travel on the wire. Credentials and store clients stay in the process that uses them.

`PaimonStorageConfigs` binds `PaimonStorageConfig` values to schemes or credential-free table URL prefixes using the same whole-segment, same-authority precedence and scheme fallback as `LakeObjectStores`. Pass the bindings to `PaimonReadOnlyTable::open_path_with_storage` and the three Paimon backfill functions with the `_with_storage` suffix. Each worker registers its own bindings with `LakeRuntimeConfig::with_paimon_storage`. `rebuild_scan` uses the worker's local `TaskContext` to resolve the table URI. The `df.lake.scan` and `df.lake.split` v1 payloads and the Paimon backfill plan, unit and receipt carry no storage settings. `Debug` and `Display` redact the endpoint, access key ID, secret access key and session token.

The bindings supply the pinned Paimon revision's `s3.*` FileIO properties. A loopback MinIO endpoint uses `path_style=true` and requires `allow_http=true` for plain HTTP. Without an endpoint, FileIO receives `https://s3.amazonaws.com` so OpenDAL cannot substitute an unchecked `AWS_ENDPOINT_URL`. Without a region, OpenDAL uses `AWS_REGION` or `AWS_DEFAULT_REGION`. The `paimon_s3` loopback test replays a pinned S3 snapshot in a fresh session and backfills two partitions while checking the original Parquet and blob sizes and ETags. AWS S3 HTTPS, virtual-hosted addressing and temporary session tokens are outside that fixture's coverage.

Ordinary Lance and Paimon table scans classify predicates individually. They accept typed scalar comparisons and `IN`, scalar null tests, boolean columns and literals, and `AND`, `OR` and `NOT` over supported operands. Both engines accept comparisons on booleans, signed integers, strings and Arrow `Date32`. Lance also accepts unsigned integers. Floating-point comparisons and patterns such as `LIKE` stay with DataFusion. An unsupported branch leaves its enclosing `OR` or `NOT` expression with DataFusion. DataFusion can still push down supported top-level conjuncts independently. DataFusion keeps the columns needed for residual filters and evaluates those filters before applying the query limit. Direct calls to `scan` must provide only supported filters. ANN prefilters and `validate_prefilter` retain the strict scalar contract and require the complete prefilter to translate.

Lance applies predicates in the fragment scanner. Paimon pushes predicates into split planning and reading, and applies a row filter before returning a batch if the native reader only guarantees pruning. Limits cross splits through a single file group when supplied to `scan`. A Paimon native limit is applied when it can run after exact filtering. Projection reads output columns and any scalar columns needed for filtering.

Top-level blobs project as `df.media_ref` v1. MIME takes the first declared value from field metadata, `fields.<column>.<key>`, or table metadata, with key order `df.media.mime`, `mime`, `content-type`. Any applicable blank declaration fails at open. Nested blob projections and Lance blob overlays are rejected at open. Lance preserves the storage block size configured by its builder. Its metadata tail prefetch can overlap inline payload bytes.

The media resolver uses a caller's object store registry, with optional scoped Paimon FileIO bindings. It validates the URI for every reference. An explicit zero-length range without an ETag returns empty bytes without storage IO. With an ETag, the resolver checks object metadata without reading payload bytes. Paimon FileIO bindings expose object length and reject a supplied ETag because their API does not expose ETags.

The `df.lake.backfill` contract has three stages. `prepare_backfill` pins the Lance snapshot and enumerates physical fragment work units. `write_backfill_unit` writes the new columns in physical row order to an immutable file for each attempt. `finalize_backfill` validates one winning receipt per fragment and publishes the schema and selected files in one atomic coordinator commit. On S3, manifest publication requires `PutMode::Create` and attempt publication requires `CopyMode::Create`. Configure Amazon S3 stores with `S3CopyIfNotExists::Multipart` for the conditional copy.

Plans, work units and receipts use typed JSON v1 envelopes with a 16 MiB limit. The backfill plan payload is v2 and pins each fragment's physical row count, deletion-file revision and deleted offset ranges. Prepare a fresh plan for any v1 payload. Work units and receipts carry the plan fingerprint. `bridge_backfill_stage` matches each stage split ID and winning Parquet file to a whole fragment of the pinned snapshot. The Parquet rows must preserve visible fragment order. The bridge fills deleted physical offsets with NULL for nullable fields and type defaults for non-nullable fields. The original deletion vectors keep those offsets invisible after the commit.

Lance backfill rejects partial fragment splits, missing or duplicate winners, stale snapshots, and deletion metadata that differs from the pin. Stage batches must match the planned schema and visible row count. The planner accepts `List`, `LargeList`, and positive-width `FixedSizeBinary` with supported child types. It rejects Arrow extension fields at every nesting level, including blob fields and `df.ai_error`.

For a deleted offset with a nullable composite field, the parent slot is NULL and its masked children are recursively filled with non-null type defaults. NULL variable-length lists have empty child ranges. Before writing, `normalize_composite_nulls` applies the same rules to masked child buffers under NULL composites in surviving rows. The parent validity, visible values, physical row addresses and original deletion vectors are preserved. The replay checks that the original data, blob and deletion files are byte-for-byte unchanged.

### Paimon Data Evolution backfill

`BackfillTarget::Paimon` through `prepare_backfill` returns `NotImplemented` with a migration message. Use the three Paimon-specific functions re-exported from `datafusion_lake::backfill`. They use the pinned Paimon `internal-api` for native, filesystem-managed main-branch tables with Data Evolution and row tracking enabled, an existing snapshot and no primary key. Shared storage must provide consistent reads and listings and atomic create-if-absent for metadata files.

1. `prepare_paimon_backfill` pins the current snapshot and its schema, allocates field IDs for new nullable columns in memory and emits one `PaimonBackfillUnit` per physical row-ID group. Planning leaves table files and metadata unchanged.
2. `write_paimon_backfill_unit` uses the worker's table FileIO to stage only the new columns and returns a `PaimonBackfillReceipt` for the attempt. Supply batches in increasing physical row-ID order using the plan's input schema, including NULL placeholders for deleted rows. Staging publishes no table metadata. `PaimonBackfillPlan`, `PaimonBackfillUnit` and `PaimonBackfillReceipt` serialize with Serde for trusted processes running the same bridge version.
3. `finalize_paimon_backfill` requires one matching receipt per planned unit. It publishes a schema and a successor snapshot referencing only the selected candidates alongside the original files. Existing row IDs and data and blob files are preserved. Missing or duplicate winners and a stale baseline detected before publication leave the table unchanged.

The schema becomes visible to the catalog before the snapshot compare-and-swap (CAS). A failed CAS can leave the schema visible without the new snapshot. Readers using the latest catalog schema can see the new fields with NULL values. Pinned readers use the schema referenced by their snapshot. Exclude concurrent table mutations, including DDL, compaction and cleanup, during publication and recovery.

Retain the baseline, plan and selected files and replay with the same receipt set. Replay can complete a schema-only publication while the baseline is still current, or return the same snapshot ID while the published snapshot is retained. If another snapshot occupies the successor ID, the operation rejects publication and an installed schema requires operator reconciliation. Keep candidate files while the outcome is uncertain and leave failed and losing candidates to reference-aware orphan cleanup after recovery.

### Distributed Lance write

1. `prepare_lance_write` checks `LanceWriteMode::{Create, Append, Overwrite}` against the destination and records the baseline version, manifest identity, Arrow IPC target schema and exact row count for each partition in a `LanceWritePlan`. Storage credentials stay in the local runtime.
2. `write_lance_fragment` streams a partition using the planned schema and row count. It writes immutable attempt files and returns a `LanceFragmentReceipt`. An empty partition returns a zero-row receipt and contributes no visible fragment.
3. `commit_lance_write` validates one winning receipt per planned partition and publishes a single version. `Append` uses `Operation::Append`. `Create` and `Overwrite` use `Operation::Overwrite`. An existing baseline is protected by `with_expected_latest_version`. With no baseline, Lance conditionally publishes the first manifest using V2 naming. A stale baseline or conflicting commit fails closed without rebasing.

Declare top-level Blob v2 columns through `LanceWriteOptions::blob_columns` or Arrow field metadata `lance-encoding:blob=true`. Unknown columns, conflicting declarations and types other than `Binary` and `LargeBinary` fail planning. New Blob v2 columns default to a 0-byte inline threshold and a 4 MiB dedicated threshold, placing payloads in external sidecars by default. `Append` preserves the existing columns' thresholds.

The coordinator stores a digest of the plan fingerprint and the sorted winning receipts in the `df.lake.write.receipts.v1` transaction property. Replaying the same plan and winners returns the version at `baseline_version + 1` while its manifest and transaction are retained. After that history is removed, a replay fails with a conflict. Failed and losing attempts can leave unreferenced files for reference-aware cleanup after the commit outcome is known.

On S3, the endpoint must support reliable conditional PUT for manifest publication and conditional copy for attempt files. Configure an `object_store` Amazon S3 client with `S3CopyIfNotExists::Multipart`. Concurrent creators must use the same manifest naming scheme because V1 and V2 use different first-version object keys. The write tests use local datasets and an in-memory S3 binding. First-manifest publication on real S3 remains unverified.

## Lake retrieval contract

The Lake Lance index builders pin the latest V2 snapshot at open. `build_lance_vector_index` trains IVF-Flat on fixed-size Float32 lists with L2, cosine or dot distance. Import `datafusion_lake::index_build::DistanceType` to configure `LanceVectorIndexOptions` without a direct `lance-linalg` dependency. `build_lance_fts_index` trains BM25 on Utf8 or LargeUtf8. The fragment reader applies deletion vectors and preserves the physical addresses of visible rows. Stable-row-ID tables use their stored row IDs as index keys. Both builders skip NULL values, and IVF-Flat also skips vectors with NULL elements. The published coverage includes every fragment in the pinned manifest, including fragments with no indexable values.

Each build reserves a new UUID directory with a create-only write. It checks the pinned manifest identity and publishes through one conditional Lance `CreateIndex` transaction. The successful commit advances the version by one. A stale baseline or a competing commit rejects publication and leaves the attempt's index files as orphans invisible to readers. S3 stores must support atomic `PutMode::Create`.

Open a snapshot with `LakeTableOptions::required_indices` listing the vector index and, for hybrid retrieval, the full-text index. Register the open handle in `LakeSearchCatalog` and register the two table functions with the host. Paimon retrieval requires Data Evolution, row tracking and global indexes. Primary-key search is unsupported.

```sql
SELECT id, _score FROM vector_search('items', 'embedding', '[1,2,3]', 10);

SELECT id, _score FROM hybrid_search(
  'items', 'embedding', '[1,2,3]', 'description', 'quartz',
  10, 60, 1.0, 2.0, 'active = true'
);
```

The UDTFs require literal `Expr` arguments at `TableFunctionImpl::call_with_args`. The host SQL planner can fold an argument before that call. The optional hybrid arguments are `rrf_k`, vector weight, text weight and `filter_sql`, in that order. The default `rrf_k` is 60 and each default weight is 1.0. The prefilter uses the scalar predicate contract above. An outer `WHERE` applies to the fused result after search.

Each route retrieves up to `k` indexed candidates. Fusion uses one-based ranks and `Float64` arithmetic, orders equal fused scores by ascending row key and returns `_score` as non-null `Float32`. The read plan fetches projected columns for the fused row ranges, restores fusion order and errors if a fused row key is missing. The exact vector oracles use single-partition IVF-flat indexes. Recall on approximate indexes depends on the engine and index configuration.

### Indexed retrieval in the worker DAG

Use a Lance binding with `dist-worker plan-dag` or the Ray SDK's `run_dag`. An optional
`#version=N` suffix pins an explicit dataset version. Without a suffix, planning opens
the latest snapshot once. Workers reopen that exact version using their local storage
configuration and check the manifest and selected index IDs. The following examples
assume a Lance dataset with `embedding`, `caption`, `camera` and `id` columns.

```bash
dist-worker plan-dag --lance-table 'items=/shared/items.lance#version=4' \
  --sql "SELECT id, _distance, _score FROM vector_search('items','embedding','[1,0]',10,'camera = ''front''',0.32)" \
  --workers 4 --output-root /shared/run/ --out search-job.json
```

```sql
SELECT id, camera, _distance, _score FROM hybrid_search(
  'items', 'embedding', '[1,0]', 'caption', 'rain storm',
  10, 60, 1.0, 2.0, 'camera = ''front'''
);
```

The worker accepts a fully covered Lance Float32 IVF-Flat index with L2, cosine or dot
distance. It probes every IVF partition in the selected segments. Hybrid retrieval
also requires a fully covered single-column row-level BM25 index. It uses plain Match
terms and scores against the snapshot's entire indexed corpus before restricting hit
eligibility. The worker rejects incomplete or overlapping segment coverage and data
overlays that change either indexed column. Paimon retrieval uses the library's local API. Use the DAG entry point for
distributed Lance retrieval.

Both functions accept a literal scalar `filter_sql` with the comparisons, `IN`,
null tests and boolean composition supported by Lance. The worker applies it inside
each shard before either arm takes its top `k`. An outer `WHERE` filters the fused
result. `vector_search` accepts optional fifth and sixth positional arguments
`filter_sql` and inclusive `max_distance`. Use SQL NULL to skip the filter when
supplying a threshold. The bound is rounded to Float32. Use `k` between 1 and
10,000. The prefilter text has a 64 KiB limit and the encoded search has a 1 MiB
limit. Candidate tasks use up to 64 disjoint fragment groups. The BM25 arm
can read beyond its local top `k` to resolve a score tie at the cutoff. It fails if
the cutoff tie is still open after 100,001 hits in one shard.

The merge deduplicates by row ID in the pinned snapshot and takes a global top `k`
per arm before applying weighted RRF. Equal raw arm scores and equal Float64 fused
scores use ascending snapshot row ID. As in the library UDTF, `_score` is the
Float32 result of summing `weight / (rrf_k + rank)` for the arms that return the row,
with one-based ranks. The worker UDTFs also add nullable Float32 `_distance`
containing Lance's raw vector-arm distance, ordered ascending. L2 is squared
Euclidean distance, cosine is `1 - cosine_similarity` and dot is `1 - dot_product`.
Rows outside the vector arm's global top `k` carry NULL distance. The merge late-reads
projected source fields from the same snapshot. Use source resource keys to join
identities across datasets or snapshots.

## Distributed Parquet worker

Use an output root dedicated to a job. On restart reuse its SQL, input inventory and `--row-key` (`--df.split_row_key`). The worker supports filesystem paths by default. Enable `--features s3` for `s3://bucket/key` URLs. End an S3 input prefix with `/` to read multiple files. Paths must be accessible to every worker, for example on a shared filesystem. Use the runtime `AWS_*` environment for S3. Enable `--features ai` for the mock backend. Enable `--features ai-http` to select `DF_DIST_LLM_BACKEND=openai`. `DF_DIST_LLM_PROVIDER` selects the provider name, and `OPENAI_BASE_URL`, `OPENAI_API_KEY` and optional `OPENAI_CA_CERT_FILE` configure the HTTP backend at runtime. Set `OPENAI_CA_CERT_FILE` to a PEM file on the planner and workers when the endpoint uses a custom CA.

With `--features ai-http`, set `DF_DIST_LLM_PROVIDERS` to a JSON object mapping provider names to HTTP settings. This selects the named configuration ahead of the single-provider environment settings.

```bash
export DF_DIST_LLM_PROVIDERS='{
  "qwen-openai": {
    "base_url": "https://chat.example.com/v1",
    "api_key_env": "DF_LLM_KEY_QWEN_OPENAI"
  },
  "gpt-gateway": {
    "base_url": "https://embed.example.com/v1",
    "api_key_env": "DF_LLM_KEY_GPT_GATEWAY"
  }
}'
export DF_DIST_LLM_PROVIDER=qwen-openai
```

Supply each API key through its named environment variable. The JSON contains variable names and endpoint configuration. An optional `ca_cert_env` names a variable containing PEM text or the path to a PEM file on the coordinator and workers. For the single-provider setup, `OPENAI_CA_CERT_PEM` supplies PEM text directly and takes precedence over `OPENAI_CA_CERT_FILE`. The backend validates the key at startup and reads it for each request.

In one SQL statement, use `"provider":"qwen-openai"` in the options for `llm()` or `vlm()`, and `"provider":"gpt-gateway"` in the options for `embed()`. Calls that omit `provider` use the name in `DF_DIST_LLM_PROVIDER` or the provider named `default` if that variable is unset. When the map has no `default` entry and no default name is configured, supply the provider name in each call.

The `df.llm.exec` v2 codec carries the Chat, Embed or Vision task kind and the Vision media expression. Workers resolve media URIs and `df.media_ref` ranges through their session's object store registry. v2 workers can decode v1 Chat jobs. Deploy v2 workers before submitting v2 plans.

For a custom HTTP S3 endpoint, set `AWS_ENDPOINT`, `AWS_ALLOW_HTTP=true`, `AWS_VIRTUAL_HOSTED_STYLE_REQUEST=false` and `AWS_REGION`. Supply credentials through the AWS runtime environment. Input and output URLs each select their own bucket.

```bash
dist-worker run-local --sql 'SELECT id FROM input' --table input=/shared/input --output-root /shared/out

dist-worker plan --sql 'SELECT id FROM input' --table input=/shared/input --out stage-job.json --output-root /shared/out
dist-worker run-split --job stage-job.json --split-id 0 --attempt-id 0 > attempt.json
dist-worker commit-split --job stage-job.json --artifact attempt.json
# Run and commit each remaining pending split before finalizing.
dist-worker finalize-stage --job stage-job.json

python3 crates/dist/python/ray_driver.py --worker dist-worker --ray-address auto \
  --pool-size 4 --max-global-inflight 2 --max-splits-per-minute 120 \
  --sql 'SELECT id FROM input' --table input=/shared/input --job stage-job.json --output-root /shared/out
```

On a Ray cluster, run the driver on the head with the cluster’s Python and Ray versions. Use `--secrets-stdin` when supplying worker credentials from the caller.

With `--ray-address auto` or no address, the driver calls `ray.init()`. Ray Client addresses such as `ray://head:10001` require matching Ray versions and matching Python major and minor versions. For example, Python 3.12 cannot connect as a Ray Client to Python 3.10. HTTP dashboard addresses belong to `ray job submit --address http://head:8265`, whose entrypoint can run the driver with `--ray-address auto`.

The input is one JSON object mapping environment names to strings. Include the worker's S3 settings, provider configuration, credential values, and any CA variables. Use `--secrets-file PATH` with a regular `0600` file as an alternative to `--secrets-stdin`. In Ray Jobs mode the file must be available to the coordinator outside the submitted working directory. With neither option, the driver can collect recognized worker settings from its existing environment.

The driver puts the environment object into Ray's object store before planning. Actors and tasks receive a tuple containing its reference and pass the values to their child processes through the environment. Keep credentials out of the job submission runtime environment because Ray's agent can log it at INFO level. The driver discards raw daemon stderr and redacts configured values in reported errors. Stage jobs carry plans and store locations. In-memory-only credential handling requires Ray's object store and any spill or fallback storage to be memory-backed.

For a job with an S3 Paimon input, the Ray environment payload excludes AWS settings. Provide them in the process environment on the coordinator and on each eligible worker node. The worker's local settings also serve other S3 inputs and outputs in that job.

For a shared worker binary, pass its local path or command name. With `--worker s3://bucket/key`, the coordinator and each actor download the executable once using boto3 first and the AWS CLI as a fallback. The binary must run on both the coordinator and worker nodes. Actor mode is the default. `--pool-size` defaults to `--concurrency` and caps the number of one-CPU actors. Use `--execution-mode task` to run the stateless worker CLI per attempt, including compatibility with binaries built before `serve`.

Use `--scheduling-strategy SPREAD` or `scheduling_strategy="SPREAD"` in the SDK to prefer Ray placement across nodes. This applies to worker actors and stateless tasks, including DAG execution. Omitting the setting uses Ray's default strategy. Verify placement with the job's finished tasks and their GCS node IDs.

Each actor runs one split at a time in a resident `dist-worker serve` process. The daemon loads the stage once and reuses its runtime, object stores, and HTTP connection pools. A dedicated Tokio reactor thread keeps the clients active while the protocol thread waits on stdin. The coordinator uses a separate local daemon for the entire job's commits and finalization. On lease expiry the driver ignores the old receipt, revokes the attempt, and retries with the next attempt ID. Revocation kills and reaps a stuck daemon before reusing its slot. A replacement daemon loads the job again using the actor's existing executable. On Linux the daemon also receives a kill signal if its actor process dies.

`--max-global-inflight` caps active split attempts across the job. `--max-splits-per-minute N` permits one initial dispatch and refills a one-token bucket every `60 / N` seconds. The coordinator queues excess work and counts retries as fresh dispatches. Backend request concurrency and retries within a split follow their own settings.

`--max-rpm` and `--max-tpm` set optional job-wide soft budgets for inference requests and total input plus output tokens across providers. The driver settles each completed attempt's reported usage in a rolling 60-second window, including reported metrics from failed or expired attempts. The first split probes alone and reserves the full budget. After a successful receipt reports usage, new attempts reserve the rounded-up mean per completed split, with a minimum of one unit per enabled budget. A new attempt normally fits only when its estimate, outstanding reservations and the window's settled usage fit both budgets. An estimate larger than a budget can run alone once both enabled windows are empty, with one warning per driver.

These budgets apply at split dispatch. Requests still run at the AI operator's configured concurrency within each split. In the coordinator's accounting window, the overrun after a normal admission is bounded above by the sum of the positive differences between actual and reserved usage for the attempts active at the last admission. At most the effective concurrency at that admission contributes. An oversized split can exceed the budget by its own usage minus the budget. Without a maximum per-split cost there is no finite upper bound on overrun. Request timestamps, usage omitted by a provider, and work lost without a final receipt are outside this accounting.

Enable `--adaptive-concurrency` to halve the effective split concurrency, rounded down with a floor of one, on any reported LLM retry or a `RATE_LIMITED` error or DLQ entry. `--adaptive-cooldown` defaults to 30 seconds after a throttle. Following that period, every `--adaptive-increase-every` consecutive retry-free successful receipts, eight by default, adds one permit up to the configured ceiling. Active attempts continue through a decrease. The ceiling is the minimum of `--concurrency`, `--max-global-inflight` when set, and the pool size and cluster CPU count in actor mode. Split pacing and usage budgets still apply. The driver JSON reports actual decreases, minimum effective concurrency and quota-blocked admission checks under `rate_limit_stats`. The SDK exposes these counters on the returned `StageResult`. They belong to that invocation and are absent when loading the persisted manifest.

`dist-worker serve` accepts newline-delimited JSON on stdin and replies with one JSON line per request on stdout. Send `{"command":"ping"}` to get the protocol name. Send `load_job` with a nonempty `job_id` and the parsed stage-job object in `job`. An optional `output_root` follows the same checkpoint-root rules as the stateless CLI. With that job ID, send `run_split` with `split_id` and `attempt_id`, `commit_split` with the resulting `receipt`, or `finalize_stage`. Success replies contain `ok: true` and `result`. Failure replies contain `ok: false` and an `error` object with `code` and `message`. A failed split can also return `metrics` collected before the error. After the last request, send `{"command":"shutdown"}` or close stdin.

`plan` writes the complete inventory and a `pending_splits` list of split and first-attempt IDs. Use the `pending_splits` list when resuming. The driver checks attempt IDs before publication. Each accepted receipt names immutable files and carries byte counts, row counts and hashes. The sink streams the full candidate files to verify their hashes during commit and also reads an existing winner before accepting it. It validates the marker identity and file presence during resume and finalization. `COMMITTED.json` selects the first durable winner per split. Later attempts accept that winner after verification, even if their output differs. `STAGE_MANIFEST.json` lists those winners in split ID order. Read the Parquet files named by the manifest.

`run-split`, `serve`, and DAG Parquet stages upload large output incrementally. Multipart publication requires atomic create-if-absent for the final object key. The worker first places an incomplete-upload placeholder at that key, then completes the upload. A receipt is issued after all its Parquet files are ready. After an interrupted publication, retry with a new attempt ID. DLQ uses worker-local temporary storage for sorting and error payloads.

Use `--stage-table name=PATH` or `--stage-dlq-table name=PATH` in `plan` to bind an upstream stage. The job keeps the existing map-only plan requirements. `query-stage` registers the two relations as `data` and `dlq` and streams one JSON object per row to stdout. Use a job output root with one finalized stage or its explicit `stages/<plan_fingerprint>/` directory. A job root with multiple finalized stages requires an explicit stage directory.

```bash
dist-worker query-stage --output-root /shared/out --sql 'SELECT count(*) AS rows FROM data'
dist-worker query-stage --output-root /shared/out --sql 'SELECT count(*) AS rows FROM dlq'
dist-worker plan --sql 'SELECT id + 1 AS id FROM upstream' \
  --stage-table upstream=/shared/out --out downstream.json --output-root /shared/downstream
```

Rust callers can register the providers returned by `StageOutputReader::data_table()` and `StageOutputReader::dlq_table()` in the session used to open the reader. The manifest paths must match the winning attempt names and the readers check every winning file's presence and every data file's byte count. The Parquet footers provide the schema, including for zero-row data files. When the manifest names zero DLQ files, `dlq` uses the data schema and returns zero rows. `COUNT(*)` works for either DLQ schema. A manifest with zero splits has no data footer and the Rust reader returns a schema inference error. SQL filters run above the provider scan. The scan supports projection and limit. Keep the published files immutable for the duration of the query.

Use `gc-stage` on a finalized stage directory or a job root with one finalized stage. Pass `--dry-run` to validate and report candidates without writes or deletes. The equivalent SDK call is `gc_stage(output_root, dry_run=True, worker="dist-worker")`.

```bash
dist-worker gc-stage --output-root /shared/out --dry-run
dist-worker gc-stage --output-root /shared/out
```

GC verifies the manifest totals and fingerprints, matches every winner to its `COMMITTED.json`, and checks each winning file's presence, data size, SHA-256 and Parquet footer row count before deletion. The manifest, all split markers and all named winners are retained. Candidates are `data.parquet` and `dlq.parquet` under `attempts/split-<16 lowercase hex digits>-attempt-<4 lowercase hex digits>/` that the manifest does not name. Other attempt objects are counted as skipped. The report shows candidate and deleted object and byte counts, up to 20 candidate paths, the retained manifest, marker and winner count, and bytes under the preserved `_replay/` prefix. Replay reservations, snapshots and retry stages stay available.

GC rejects local symlink escapes for winner and candidate paths. Keep the filesystem directory layout stable during collection. Published winner paths stay immutable, so late writes can only add orphan candidates and can never put a winner in the deletion set. Run GC again to collect orphans written after listing. After deletion the worker reopens the stage and decodes both tables to check row counts against the manifest. An interrupted or partially failed delete can be retried. Repeating a successful collection without new writes deletes zero objects.

GC sees object keys, including placeholders and objects created by late completions. An unfinished S3 multipart upload is tracked separately by the store. Workers attempt to abort uploads on ordinary failure or cancellation. Configure the bucket's `AbortIncompleteMultipartUpload` lifecycle rule for abandoned uploads after worker termination, with an age longer than an active attempt can run.

Add `crates/dist/python` to `PYTHONPATH` to use the SDK. `run_stage()` launches the Ray driver with the current Python interpreter and worker environment. It returns the metrics and winner paths from finalization. `StageResult.load()` accepts the same root as `query-stage`, and `StageResult.from_manifest()` accepts a specific manifest file or S3 object. Install `boto3` to load an S3 manifest. The result exposes only the selected paths, with absolute local paths or S3 URIs in split ID order. Storage engines open those paths directly.

JSON decode failures report the source, location, byte length, and parser position when available. A complete invalid driver reply or manifest object fails immediately. Manifest GETs retry a bounded number of times for typed transport interruptions, truncated bodies, or temporary service responses. A retry after receiving an ETag is conditional on that ETag.

```python
from stage_sdk import StageResult, run_stage

result = run_stage(
    sql="SELECT id FROM input",
    tables={"input": "/shared/input"},
    output_root="/shared/out",
    worker="dist-worker",
    ray_address="auto",
)
assert StageResult.load("/shared/out").data_uris() == result.data_uris()
print(result.output_rows, result.dlq_uris())
```

Pass `execution_mode`, `pool_size`, `max_global_inflight`, and `splits_per_minute` to control dispatch through the SDK. Set `max_rpm`, `max_tpm`, `adaptive_concurrency`, `adaptive_cooldown`, and `adaptive_increase_every` to configure the feedback-based limits. The driver defaults to actor mode, and `pool_size` applies to actors. Pass table bindings through `tables`, `stage_tables`, `stage_dlq_tables`, `lance_tables`, or `paimon_tables`. Each accepts a name-to-path mapping or an iterable of `name=path` strings. Table names must be unique across the bindings. Pass a worker environment dictionary in `secrets` for stdin transport or a regular mode-0600 file in `secrets_file`.

### Portable DAG worker and Ray

Use one fresh output root per invocation and make the input and output stores
available to every worker. Paimon table bindings accept shared paths and S3 URIs.
The coordinator and worker processes reconstruct S3 and Lake runtime
bindings from their environment. Job files carry store origins and pinned scan
assignments.

```bash
dist-worker plan-dag --table 'items=/shared/items' \
  --sql 'SELECT kind, COUNT(*) AS n FROM items GROUP BY kind ORDER BY kind' \
  --output-root /shared/new-run --out dag.json --workers 4
dist-worker start-dag --job dag.json
dist-worker run-dag-task --job dag.json --stage-id 0 --task-id 0 --attempt-id 0 > receipt.json
dist-worker commit-dag-task --job dag.json --receipt receipt.json
```

The `df-dag-job-v1` envelope contains a topological inventory and the final
output root. A stage has its own physical plan protobuf, Arrow schema protobuf,
fingerprint, task count, retry policy, and write distribution and ordering.
Input leaves identify their producer stage. A shuffle input maps physical
partition `p` to bucket `p` or to the committed producer task `p`. A broadcast
input reads the complete build stage. The coordinator commits only eligible
attempts and calls `finalize-dag --stage-id N` after every task in stage `N`
commits. Downstream bindings require those stage publications. The equivalent
serve commands are `load_dag`, `start_dag`, `run_dag_task`, `commit_dag_task`,
`finalize_dag`, and `cleanup_dag` under `df-worker-serve-v1`.

An effectful stage claims each task once with an immutable marker before
execution. It publishes a Parquet manifest and DLQ alongside the original
Arrow exchange. Downstream operators use the immutable Arrow batches, including
any error envelope fields referenced in SQL. Set `row_key` to the name of a
unique field in that stage's schema with a non-null value on every row when
using error envelopes. A lost effectful attempt fails the DAG. A downstream
attempt can retry against the same committed input. The final stage publishes
through the standard Parquet sink and is readable with `query-stage` or
`StageResult.load(output_root)`.

```python
from stage_sdk import run_dag

result = run_dag(
    sql="SELECT kind, COUNT(*) AS n FROM items GROUP BY kind ORDER BY kind",
    tables={"items": "/shared/items"},
    output_root="/shared/new-ray-run",
    execution_mode="actor",
    pool_size=4,
    concurrency=4,
)
```

Actor mode shares the worker pool across stages. Task mode starts a separate
worker process per Ray task. Local mode runs worker processes without Ray.
Split and inference admission and AIMD share one coordinator across stages.
Use either `pool_size` or its alias `worker_pool` in actor mode. `result.stages`
lists the stage IDs, plan fingerprints, manifest paths and available counts.
Opt in to `cleanup_intermediate_shuffle` to retire pure shuffle data after the
final publication. Checkpointed inference stages and their DLQ remain readable.
The retirement inventory remains available for retrying interrupted deletions.

```bash
cargo nextest run --locked --cargo-profile ci -p datafusion-dist --all-features \
  --test shuffle_dag --test worker -E 'test(dag::)'
python3.10 -B -m unittest discover -s crates/dist/python -v
DIST_WORKER_DAG_E2E=/absolute/path/dist-worker \
  python3.10 -B -m unittest discover -s crates/dist/python -p test_dag.py -v
```

### Window, union and non-equi join DAGs

Partitioned windows colocate matching window keys and sort within each output
partition. A window without partition keys uses one input partition. Window
frames, ties and NULL placement follow DataFusion. Supply a tie-breaker to
make row numbering deterministic when the window's order keys can tie.

`UNION ALL` retains the multiplicity of every input. `UNION DISTINCT` uses
an aggregate across all inputs. The worker can also interleave children
that share a hash layout.

A non-equi nested-loop join checks both committed input manifests before
reading their Arrow IPC payloads. Each join permits up to 1,048,576 total
input rows, 128 MiB of total IPC payload and 16,777,216 candidate row pairs.
The candidate limit applies before evaluating the predicate or a downstream
`LIMIT`. Each task also caps decoded Arrow input and output at 128 MiB per
stream. These limits describe row counts and stream sizes.

Each task that probes a partition independently can broadcast the build
if the join does not emit deferred build rows and there are 2 to 64 probe
partitions. The build can have up to 32,768 rows and 8 MiB of IPC payload
and decoded Arrow data per task. One pass over the probe tasks can read
up to 128 MiB of build IPC. Otherwise the join gathers both
inputs, with only task 0 emitting rows when the layout reserved probe slots.
Each attempt opens the same committed inputs and runs a fresh DataFusion
join with a single probe partition.

```bash
cargo nextest run --locked --cargo-profile ci -p datafusion-dist --all-features \
  --test shuffle_dag -E 'test(relations::)'
```

### Lake stage bindings

Build `dist-worker` with `--features lake` to plan Lance and Paimon scans. Add `s3` for S3 tables and `ai-http` for HTTP inference. Use repeatable `--lance-table name=PATH_OR_URI` or `--paimon-table name=PATH_OR_URI` with `plan`, `plan-dag`, or `run-local`. The Ray driver accepts both flags. For a daemon, send `plan` with an `options` object containing `sql`, optional `output_root` and `sink.row_key`, and any binding arrays `tables`, `stage_tables`, `stage_dlq_tables`, `lance_tables`, `paimon_tables`. Pass the returned stage job to `load_job` or write it as the stateless worker's job file.

The Lance planner records S3 bucket origins. Workers rebuild the bucket bindings from the AWS environment before opening the recorded snapshot. Scans emit Blob references. Vision inference resolves those references through `LakeMediaResolver` when it needs the payload.

Paimon bindings accept local paths, `file://` URIs, and credential-free `s3://bucket/table` URIs. The Lake scan template and split payload carry the table path, snapshot and schema identity. The planner pins the current snapshot and the worker reopens that snapshot using its own FileIO. For S3, each process reads `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and an optional `AWS_SESSION_TOKEN`. Endpoint precedence is `AWS_ENDPOINT_URL_S3`, `AWS_ENDPOINT_URL`, then `AWS_ENDPOINT`. Region precedence is `AWS_REGION`, then `AWS_DEFAULT_REGION`. Path-style is the default. Set `AWS_VIRTUAL_HOSTED_STYLE_REQUEST=true` for virtual-hosted addressing. An HTTP endpoint requires `AWS_ALLOW_HTTP=true`.

### Lance backfill

```bash
dist-worker run-local --lance-table clips=/shared/clips.lance \
  --sql 'SELECT id AS row_key, score * 2 AS score_v2 FROM clips' \
  --row-key row_key --output-root /shared/clip-scores

dist-worker backfill-lance --dataset /shared/clips.lance \
  --stage-output-root /shared/clip-scores
```

Backfill requires the current Lance snapshot, one winning split covering each whole fragment, every visible row, Lake split provenance and zero DLQ rows. Use an unfiltered scan with order-preserving projections for positional alignment. For operators that may reorder rows, include an unchanged source column as `--row-key`. Its keys must be unique and non-null within each fragment. Backfill reads the pinned fragment's visible keys, aligns the winners, and consumes the key column. It fills deleted physical offsets with NULLs or type defaults for non-nullable fields and retains the deletion vectors. Use a stage finalized directly from the Lake scan. Backfill rejects row ranges and replay-merged manifests. Paimon backfill requires atomic schema-and-snapshot publication.

The single `backfill-lance` command runs the three steps sequentially and returns `{"dataset_version": N}`. To distribute the work, prepare the job once, launch a writer per fragment, and finalize with one selected receipt per fragment. This example uses a two-fragment job with IDs 0 and 1. Read `units[].fragment_id` from the actual job to obtain the full inventory.

```bash
dist-worker prepare-lance-backfill --dataset /shared/clips.lance \
  --stage-output-root /shared/clip-scores --out backfill-job.json
dist-worker write-lance-backfill-unit --job backfill-job.json --fragment-id 0 --attempt-id 0 > receipt-0.json &
first=$!
dist-worker write-lance-backfill-unit --job backfill-job.json --fragment-id 1 --attempt-id 0 > receipt-1.json &
second=$!
first_status=0
second_status=0
wait "$first" || first_status=$?
wait "$second" || second_status=$?
if [[ $first_status == 0 && $second_status == 0 ]]; then
  jq -s . receipt-0.json receipt-1.json | dist-worker finalize-lance-backfill --job backfill-job.json
fi
```

The `df-lance-backfill-job-v1` JSON carries the Lake plan and dataset URI, physical fragment inventory, alignment mode, input schema, stage store and root, and winner checkpoints. Each checkpoint includes the split bytes, relative Parquet path, size, SHA-256 and visible row count. Workers use the whole checkpoint inventory to validate the split bindings. Each worker downloads and validates its assigned winner and, for key alignment, scans only its assigned fragment's source keys. Writers publish immutable column files. The coordinator commits the new schema and column files in one manifest publication.

Increase `--attempt-id` when retrying a fragment in a prepared job. The receipt ID combines its scheduler attempt number with a SHA-256 digest of the job fingerprint, fragment ID and attempt number. The job fingerprint binds a unique preparation to its Lake plan and winner inventory. The coordinator rejects missing, duplicate and foreign receipts. If a worker exhausts its attempts, the SDK leaves the dataset at its baseline. If the dataset advances between preparation and finalization, prepare again from a stage pinned to the current source snapshot. An atomic manifest create conflict is surfaced to the caller.

Abandoned attempts and losing concurrent backfills can leave unreferenced files in Lance's data directory. Use Lance's `cleanup_old_versions` with your dataset retention period. By default it retains unverified files for seven days so in-progress writers can finish. Use `delete_unverified=true` for earlier removal only after draining all writes to the dataset. Lance version cleanup also removes old snapshots eligible under the configured retention period.

The `df-worker-serve-v1` daemon accepts `prepare_lance_backfill` with `dataset` and `stage_output_root`. Send `write_lance_backfill_unit` with `job`, `fragment_id` and `attempt_id`, or load the job once with `load_lance_backfill_job` and send its `job_id` on writes. Send `finalize_lance_backfill` with `job` and the receipts array. All use the same reply envelope as stage commands.

```python
from stage_sdk import backfill_lance

version = backfill_lance(
    "/shared/clips.lance",
    "/shared/clip-scores",
    worker="dist-worker",
    execution_mode="actor",
    concurrency=4,
    pool_size=4,
    timeout=60,
    max_attempts=3,
)
```

The SDK defaults to `local` subprocesses. Choose `actor` or `task` for Ray. All three modes use the same attempt timeout and retry policy. `pool_size` applies to actors. A Ray address selects a cluster for the Ray modes. Supply credentials with `secrets` or a mode-0600 `secrets_file`. The SDK sends the environment settings to the driver over stdin and the driver passes a Ray object reference to actors or tasks.

S3 backfill uses create-only copies for new column files and conditional puts for manifest publication. When `AWS_COPY_IF_NOT_EXISTS` is unset, `dist-worker` checks the staged object's size with HEAD, reads the bytes, then publishes with a single conditional `PutObject` (`PutMode::Create` and `If-None-Match: *`). The gateway must enforce that condition, which Dist already requires for its commits. A conflicting destination is preserved. Explicitly setting `AWS_COPY_IF_NOT_EXISTS` selects the native object-store mode. In native `multipart` mode, the gateway must support `UploadPartCopy` and enforce `If-None-Match: *` on `CompleteMultipartUpload`. Some S3-compatible gateways ignore that completion condition.

The default create-only copy limit is 64 MiB per staged column file. The compatibility fixture produced 346-byte files for a single score column across three fragments. The limit leaves room for larger fragments while bounding payload memory, which grows with the file size and adds up across concurrent copies. Set `DF_DIST_S3_CREATE_COPY_MAX_BYTES` to a positive decimal byte count to allow larger files with the default copy mode. Invalid values fail during S3 store construction. A file above the limit, or a byte count that differs from HEAD, fails before the destination is written.

The in-memory and loopback S3 tests exercise all three phases with a percent-encoded S3 path. The tests count winner GETs per worker, and the loopback gateway requires a conditional put for column publication. It rejects a duplicate put and returns `411 MissingContentLength` for the native multipart copy without a content length. Backfill reports the operation, fragment, dataset or object path, error variant, and available HTTP status and S3 code. Lance errors such as `CommitConflict`, `Schema` and `IO` appear as allowlisted labels. Diagnostics omit gateway response bodies, request URLs and raw Lance error text. Gateway compatibility requires a separate test against the actual endpoint.

### Lance index build

Use `build-lance-index` on a local Lance dataset or an S3 dataset bound through the AWS environment. Build an IVF-Flat vector index on a fixed-size list of Float32 values or a BM25 full-text index on a string column. Vector builds default to one IVF partition with `l2` distance. The supported metrics are `l2`, `cosine` and `dot`. Only vector builds accept `--num-partitions` and `--metric`. Default names use the `_ivf_flat` or `_fts` suffix. The reply contains `dataset_version` and `index_name`.

```bash
dist-worker build-lance-index --dataset /shared/clips.lance --column embedding --kind vector \
  --num-partitions 4 --metric cosine --name clip_vectors
dist-worker build-lance-index --dataset /shared/clips.lance --column caption --kind fts
```

The SDK equivalent is `build_lance_index(dataset, column, kind="vector", num_partitions=4, metric="cosine")`. It returns the same fields as the CLI.

### Receipts and DLQ replay

Worker receipts carry `input_tokens`, `output_tokens`, `llm_requests` and `llm_retries` under `metrics`. Token counts use the usage reported by the provider for successful responses. A response without usage contributes zero tokens. Requests count backend attempts, including retries. The manifest keeps the counters under each winning split's `metrics` and sums them at the top level. Older receipts and checkpoints default missing usage counters to zero.

`llm_usage_by_provider` records `input_tokens`, `output_tokens` and `requests` by resolved provider name in split metrics and in the stage manifest. The stage map merges winning splits. Older checkpoints without the map still contribute their aggregate counters. In a stage resumed from those checkpoints, provider totals cover the splits that recorded provider attribution. Provider names use ASCII letters, digits, underscores, periods or hyphens.

`df.ai_error` columns require an explicit non-null output row key. A row with any failed envelope is routed to the DLQ, with one entry per failed column and stable ordering by row key and column name. A successful row retains the Arrow value type. The Python suite uses an injected executor and requires neither Ray nor a network connection.

Replay into a dedicated output root with the original Parquet source and a query that returns the same data schema as the base stage. Use `--stage-table input=PATH` for a manifest-backed source. The worker snapshots only the distinct failed keys before planning the SQL. A base without failures skips source access and SQL planning.

```bash
dist-worker replay-dlq --base-output-root /shared/base --output-root /shared/replayed \
  --table input=/shared/input --row-key id \
  --sql "SELECT id, llm(prompt, 'retry-model', '{\"on_error\":\"envelope\"}') AS label FROM input"

dist-worker query-stage --output-root /shared/replayed --sql 'SELECT COUNT(*) FROM data'
```

For Ray, pass `--execution-mode actor` or `--execution-mode task` and optionally `--ray-address`. Actor mode accepts `--pool-size`. Install Ray in the driver's Python environment and supply `--ray-driver PATH` or `DF_DIST_RAY_DRIVER` if the driver scripts are installed separately. `--secrets-stdin` reads the same environment JSON as the Ray driver. The Python SDK exposes `replay_dlq(...)`, which accepts the same coordinator limits as `run_stage()` and returns a `StageResult`. Supplying a scheduling limit selects actor mode by default for both the worker CLI and SDK. Explicit local replay requires omitting Ray scheduling options.

The replay summary includes `prev_data_rows`, `new_data_rows`, and `remaining_dlq_rows` as unique-key counts. The manifest's `dlq_rows` still counts failed cells. For a key with multiple failed cells, the checkpoint must include the split's original row count so the worker can verify key uniqueness. The output keeps upstream successful Parquet files byte for byte and reports inference usage from the replay's winning splits. The worker checks the winner checksums, schema, row counts and key sets before publishing `STAGE_MANIFEST.json`. Both `query-stage` and `StageResult.load()` read the published root directly. Replay assigns new split fingerprints and drops Lake backfill provenance. Use a stage finalized directly from the Lake scan for `backfill-lance`.

The coordinator holds the key set in memory and buffers one winning Parquet object at a time for integrity checks and copying. `--batch-size` bounds the number of selected source rows written to each retry input file. Temporary snapshots and retry receipts stay under `_replay/`. Concurrent invocations can execute separate attempts. The first valid manifest wins, and repeating the same request after publication returns that winner's counts. Restarting a failed invocation can repeat inference for the base's failed keys.

The daemon also accepts `{"command":"replay_dlq","options":{...}}` for local execution. The options are `base_output_root`, `output_root`, `sql`, `row_key`, and optionally `table`, `stage_table`, or `batch_size`.

```bash
cargo nextest run --locked --cargo-profile ci -p datafusion-dist --bin dist-worker
cargo nextest run --locked --cargo-profile ci -p datafusion-dist --features ai -E 'test(manifest_table::) + test(query_stage_and_plan_next_stage)'
cargo nextest run --locked --cargo-profile ci -p datafusion-dist --test worker serve
cargo nextest run --locked --cargo-profile ci -p datafusion-dist -E 'test(gc::)'
cargo nextest run --locked --cargo-profile ci -p datafusion-dist --features ai -E 'test(replay)'
cargo nextest run --locked --cargo-profile ci -p datafusion-dist --features ai --test worker multimodal_parquet_outputs
cargo nextest run --locked --cargo-profile ci -p datafusion-dist --features ai-http --test worker openai_ca_cert
cargo nextest run --locked --cargo-profile ci -p datafusion-dist --features ai-http --test worker run_split_reports_raised_rate_limit
cargo nextest run --locked --cargo-profile ci -p datafusion-dist --features lake --test worker -E 'test(lake::)'
cargo nextest run --locked --cargo-profile ci -p datafusion-dist --features lake,s3 --bin dist-worker job::s3_tests
cargo tree --locked -p datafusion-dist --features ai
cargo tree --locked -p datafusion-dist --features ai-http
python3 -m unittest discover -s crates/dist/python -v
```

With Ray and PyArrow installed locally, set `DIST_WORKER_E2E` to the built `dist-worker` executable and rerun the Python suite to exercise the actor pool and read back its committed Parquet output from four generated files. Set `DIST_WORKER_REPLAY_E2E` to a worker built with `ai` and install PyArrow to exercise both Ray replay modes with the mock inference backend. Set `DIST_WORKER_429_E2E` to a worker built with `ai-http` to exercise adaptive concurrency after a raised HTTP 429 in both Ray modes. Set `DIST_WORKER_LAKE_E2E` to a worker built with `lake` to exercise key-reordered Lance backfill with deletion vectors and partitioned Paimon replay.

## Distributed scheduler replay

```bash
PROPTEST_CASES=256 DIST_LEASE_PROPTEST_SEED=3099 \
  cargo nextest run --locked --cargo-profile ci -p datafusion-dist --test dist scheduler_props
PROPTEST_CASES=4096 DIST_LEASE_PROPTEST_SEED=3099 \
  cargo nextest run --locked --cargo-profile ci -p datafusion-dist --test dist scheduler_props
```

The default seed is `0xc1b` (3099). If both seed variables are set, proptest's
`PROPTEST_RNG_SEED` overrides `DIST_LEASE_PROPTEST_SEED`.

With the [official TLC JAR](../crates/dist/specs/README.md#replay-with-tlc),
run both exhaustive model configurations with deadlock checking enabled.

```bash
for config in LeasedSplitQueue LeasedSplitQueueHardCap; do
  java -XX:+UseParallelGC -cp "${TLC_JAR:-${XDG_CACHE_HOME:-$HOME/.cache}/tla-plus/tla2tools.jar}" tlc2.TLC \
    -workers auto -noGenerateSpecTE -metadir "/tmp/tlc-states-$config" \
    -config "crates/dist/specs/$config.cfg" crates/dist/specs/LeasedSplitQueue.tla
done
```

## AI session registration

The default AI features include `session`. Use `SessionStateBuilderAiExt::with_ai()` after setting the session config and installing any standard DataFusion features. Use `session_context_with_ai()` for a session with default DataFusion features. The `runtime` and `http` features can be used with defaults disabled for consumers that only need inference and execution.

```bash
cargo nextest run --locked --cargo-profile ci -p datafusion-ai --features session --test llm --test ai_assembly
cargo nextest run --locked --cargo-profile ci -p datafusion-ai --features session,http --test llm
```

## AI custom CA loopback

Python 3 and the OpenSSL CLI generate an ephemeral CA and server certificate. The test checks that the default trust store rejects the server and that `ca_cert_pem` enables a successful request.

```bash
cargo test --locked --profile ci -p datafusion-ai --features http --test http -- --ignored custom_ca_controls_trust
```

## AI structured output

Pass `response_schema` in the constant options for `llm()` or `vlm()` to get a typed Arrow struct.

```sql
SELECT llm(
  text,
  'model',
  '{"response_schema":{"type":"object","properties":{"label":{"type":"string","enum":["yes","no"]},"score":{"type":"number"}},"required":["label"]},"on_error":"envelope"}'
) AS result FROM input;
```

Property declaration order determines the Arrow field order and is preserved when workers decode canonical options. Objects must have non-empty `properties`. Arrays use one `items` schema. Strings, booleans, signed 64-bit integers and finite numbers map to Arrow `Utf8`, `Boolean`, `Int64` and `Float64`. Missing optional properties and explicit nulls in nullable fields become Arrow nulls. Undeclared properties are rejected. The schema has a maximum depth of 16 and at most 1024 properties across all objects.

With the default `schema_mode: "strict"`, the HTTP backend sends `response_format.type = "json_schema"` with closed objects and every property marked as required. Optional properties use a nullable type in the request.

For gateways with limited response format support, `json_object` sends `response_format.type = "json_object"` and adds compact, normalized JSON Schema instructions to the system message. `prompt_only` uses the same instructions as the entire schema request. Both modes append the instructions to any user system message after two newlines. They accept a single surrounding ` ```json ` fence before validating the completion. All three modes use the same typed validation, including exact JSON types. Non-default modes require `response_schema`, and `extra_body.response_format` conflicts with `response_schema` in every mode.

Set `schema_retries` to an integer from 0 to 3 to resend a row whose completion fails validation. The default is 0. A positive value requires `response_schema`. Each resend counts toward `llm_requests`, `llm_retries` and the selected provider's request total. Reported token usage includes malformed completions and resends. A row that continues to fail validation after its retries produces a non-retryable `SCHEMA_MISMATCH`. With `on_error: "envelope"`, a successful row keeps its typed value and its error fields are null.

```bash
cargo test --locked --profile ci -p datafusion-ai --lib schema
cargo nextest run --locked --cargo-profile ci -p datafusion-ai --test runtime -E 'test(structured_) | test(schema_retr) | test(worker_decode_preserves_schema_order)'
cargo nextest run --locked --cargo-profile ci -p datafusion-ai --features http --test http
cargo nextest run --locked --cargo-profile ci -p datafusion-ai --features session,http --test llm structured_chat_sql
cargo nextest run --locked --cargo-profile ci -p datafusion-ai --features session --test ai_assembly
```

## AI embedding dimensions

For embedding providers that support a configurable output size, set `send_dimensions: true` in `embed()` options. The HTTP backend forwards `dimension` as `dimensions` to `/v1/embeddings`. With the default `false`, the body contains `model` and `input`. The operator validates the returned vector size in both cases. `send_dimensions` is accepted only for `embed()`.

```bash
cargo nextest run --locked --cargo-profile ci -p datafusion-ai --features http --test http embeddings_send_dimensions
cargo nextest run --locked --cargo-profile ci -p datafusion-ai --features session,http --test llm parquet_sql_embeds_text
```

## AI multimodal embedding and reranking

`embed(text, media, model, options_json)` accepts the same media references and list types as `vlm()`. A row can supply text, media, or both. A row with two NULL inputs yields NULL. The three-argument `embed(text, model, options_json)` retains the text-only HTTP body.

`rerank(query, candidate, model, options_json)` returns a nullable `Float32` score. The candidate is text by default. A `df.media_ref` or a list of those references is a media document. Set `"candidate_type":"media"` to resolve string candidates or lists of strings as URIs. A NULL query or candidate yields NULL without resolving media or submitting inference. With `"on_error":"envelope"`, `df.ai_error` wraps the nullable value and carries per-row diagnostics.

The executor processes `rerank()` and media-enabled `embed()` one input `RecordBatch` at a time. It runs requests concurrently within each batch up to `inflight_limit` and processes successive batches in sequence. Rerank groups documents by query within the current batch and caps each request by both the configured and provider batch limits. Small upstream batches can therefore yield lower concurrency than `llm()` and `vlm()`.

The HTTP backend restores document order from response indices. It sends at most one image per input for embedding and reranking. Custom providers receive resolved media lists in input order.

```bash
cargo nextest run --locked --cargo-profile ci -p datafusion-ai --features http -E 'test(multimodal) + test(rerank) + test(embeddings_send_dimensions)'
cargo nextest run --locked --cargo-profile ci -p datafusion-ai --features session,http --test llm multimodal
cargo nextest run --locked --cargo-profile ci -p datafusion-dist --features ai --lib ai::tests
```

## AI vision with multiple images

`vlm()` accepts a string URI, a `df.media_ref` v1 value, or a `List`, `LargeList`, or `FixedSizeList` with either element type. The HTTP backend sends text first and then images in list order.

Set `max_media_items` to cap images per row (default 16, maximum 64), `max_row_media_bytes` to cap total image bytes per row (default 32 MiB, maximum 128 MiB), and `max_media_bytes` to cap bytes per image (default 8 MiB, maximum 32 MiB). The resolver receives the smaller of the per-image cap and the row's remaining budget. A budget failure stops reads for that row.

A NULL prompt or NULL media value skips resolution and inference. With `on_error: "envelope"`, all four envelope fields are NULL. Empty lists, NULL elements, invalid URIs, and budget violations are permanent row errors handled by `on_error`.

Custom `LlmBackend` implementations receive one `LlmRequest::media` slot per prompt. Each vision slot is now `Some(Vec<ResolvedMedia>)` in input order, with one image for a scalar reference. Text-only prompts still use `None`.

```bash
cargo nextest run --locked --cargo-profile ci -p datafusion-ai --features http vision
cargo nextest run --locked --cargo-profile ci -p datafusion-ai --features session,http --test llm vision
cargo nextest run --locked --cargo-profile ci -p datafusion-ai --features session,http --test llm parquet_sql_isolates_multi_image_and_schema_errors
```

## AI vision image downsampling

Set `image_max_edge` to an integer between 16 and 8192 to preprocess images after resolution in `vlm()`, media-enabled `embed()`, and media-candidate `rerank()`. `image_output_format` accepts `preserve` (the default), `jpeg`, or `png`. `image_jpeg_quality` accepts integers from 1 to 100 and defaults to 85 for re-encoded JPEGs. Both options require `image_max_edge`. Setting JPEG quality with `image_output_format: "png"` is a planning error.

| Input                                       | `image_output_format` | Long edge at or below the limit | Long edge above the limit      |
| ------------------------------------------- | --------------------- | ------------------------------- | ------------------------------ |
| PNG                                         | `preserve` or `png`   | Original bytes                  | Resize to PNG                  |
| PNG                                         | `jpeg`                | Transcode to JPEG               | Resize to JPEG                 |
| JPEG                                        | `preserve` or `jpeg`  | Original bytes                  | Resize to JPEG                 |
| JPEG                                        | `png`                 | Transcode to PNG                | Resize to PNG                  |
| Interlaced PNG, WebP, GIF, unsupported JPEG | Any                   | Follow `image_resize_fallback`  | Follow `image_resize_fallback` |

The worker validates supported images and derives MIME from their bytes. Resizing uses an integer area average and rounds the scaled dimensions to the nearest pixel with a minimum of 1. PNG output uses zlib level 6. JPEG output uses baseline coding and preserves grayscale sources. To encode alpha or `tRNS` as JPEG, the worker composites each color channel on white with `round((color * alpha + 255 * (255 - alpha)) / 255)`. Resized or transcoded output omits ancillary metadata, including EXIF and ICC. The per-image and per-row byte limits apply to both the resolved input and the bytes sent for inference.

The worker checks JPEG dimensions before reading decoder metadata, then checks the decoder's dimensions and pixel count against the frame and `min(64 Mi pixels, max_media_bytes)` before decoding. Supported PNGs use 8-bit gray, gray-alpha, RGB, or RGBA samples. PNG inflation is limited to the declared scanlines, and decoded PNG pixel bytes must also fit `max_media_bytes`. The JPEG decoder's output length is limited to the verified size of one byte per grayscale pixel or three bytes per RGB pixel, at most 24 MiB with the default limit. The decoder runs at full resolution. Its working memory also includes padded sample planes and queued coefficient rows. Budget up to 192 bytes per padded 8×8 component block for those buffers in a sequential JPEG, plus up to 128 more bytes per block for retained coefficients in a progressive JPEG. Row scratch, decoder thread stacks, compressed input and metadata are additional.

JPEGs truncated without an end-of-image marker and supported JPEGs with more than 128 scans are rejected before decoding. When the marker is present but the entropy-coded scan ends early, the decoder can produce a padded image of the declared dimensions. Media integrity relies on the `df.media_ref` length check and the ETag check when an ETag is supplied.

Interlaced 8-bit PNG, WebP, GIF, and unsupported JPEG modes such as CMYK/YCCK, 12-bit, lossless, and arithmetic coding follow `image_resize_fallback` after header validation. The default `passthrough` sends the original bytes and preserves any supplied MIME type. When MIME is absent, the worker uses the detected type. The `error` mode emits a non-retryable media error. Malformed images, invalid dimensions, unsupported PNG sample types, and image preprocessing failures are also non-retryable media errors handled by `on_error`. `image_resize_fallback` requires `image_max_edge`.

```bash
cargo test --locked --profile ci -p datafusion-ai --lib llm::image::tests
cargo nextest run --locked --cargo-profile ci -p datafusion-ai --test runtime vision_resize_isolates_mixed_formats_and_honors_fallback
cargo nextest run --locked --cargo-profile ci -p datafusion-ai --features session,http --test llm vision_validates_image_resize_options_at_planning
cargo nextest run --locked --cargo-profile ci -p datafusion-ai --features session,http --test llm parquet_sql_vision_downsamples_images_and_retries_schema_rows
cargo nextest run --locked --cargo-profile ci -p datafusion-ai --features session,http --test llm sql_vision_transcodes_png_to_jpeg_over_http
cargo nextest run --locked --cargo-profile ci -p datafusion-ai --features session,http --test llm parquet_sql_transcodes_images_for_embed_rerank_and_vlm
```

## AI media references from MP4

`mp4_keyframe_refs(uri, mp4_bytes[, max_frames])` reads a complete `moov` box from a binary value and returns a list of `df.media_ref` v1 elements without opening the URI. The bytes can be the whole MP4 or a head or tail range that contains `moov`. The byte offsets refer to the original object. Each element carries the supplied URI, the sample's offset and length, MIME, and a NULL ETag. NULL URI or bytes produce a NULL list. A missing video track or an empty sync set produces an empty list. Invalid arguments and malformed metadata fail execution.

The function uses the first video track and its `stsd`, `stsc`, `stsz`, `stco` or `co64`, and optional `stss` tables. With no `stss`, every sample is eligible. `max_frames` accepts an integer from 1 to 1024 and defaults to 16. From `n` eligible samples, it selects `k = min(n, max_frames)` at indices `floor(i * n / k)` for `i` from 0 to `k - 1`, in sample order. The parser bounds box counts, nesting, and the number of samples. Compact `stz2` sample sizes produce an execution error. Samples stored in `moof` fragments are outside this function's scope.

MIME comes from the first sample description. `mjpg`, `jpeg`, and `MJPG` map to `image/jpeg`. Self-contained JPEG samples can go directly to `vlm()`. `avc1` and `avc3` map to `video/h264`, and `hvc1` and `hev1` map to `video/hevc`. Those ranges contain AVCC or HVCC length-prefixed NAL units and require a downstream video decoder. Passing them directly to `vlm()` produces a non-retryable media error. Other codecs map to `application/octet-stream`.

```bash
cargo nextest run --locked --cargo-profile ci -p datafusion-ai -E 'test(mp4::tests)'
cargo nextest run --locked --cargo-profile ci -p datafusion-ai --features session,http --test llm mp4_keyframe_refs_returns_media_ranges_and_plans_as_vision_input
cargo nextest run --locked --cargo-profile ci -p datafusion-ai --features session --test llm rerank_rejects_h264_media_before_resolving
```

## AI MP4 time windows and media transforms

`mp4_clip(media, start_ms, end_ms[, options_json])` selects a half-open window on the first video track's presentation timeline. Start and end are nonnegative `Int64` millisecond expressions and may come from columns. The clip starts at the most recent usable sync sample at or before the requested start, such as an H.264 IDR. The remux copies compressed samples and codec configuration and retains the decode order needed for the selected presentation window. The end is aligned to whole sample intervals. An end beyond the visible video duration or a window without a usable sync sample fails the row.

`keep_audio` defaults to `false`. Set it to `true` to keep overlapping audio packets, align them with the clipped video, and preserve any leading audio delay. `max_samples` defaults to 65,536 and caps the source samples across retained tracks. `max_clip_bytes` defaults to 32 MiB and caps the remuxed container, including metadata. The remuxer accepts a byte limit up to 128 MiB. The SQL executor also enforces a 32 MiB cap per input and output item. The MP4 must be self-contained and non-fragmented. The edit list can contain one normal-rate media edit and an optional leading empty edit.

The executor loads the complete MP4 into memory before remuxing. It currently resolves each reference within its row and uses the full input bytes to find `moov`. The output field declares `video/mp4`. The OpenAI-compatible backend sends a `video_url` content block with a `data:video/mp4;base64,...` URL for `vlm()` and multimodal `embed()`. The inference operators enforce their own `max_media_bytes` limit (8 MiB by default) and row media budget. The existing image-only request bodies retain their encoding.

The `.with_ai()` session registers `mp4_clip` and the three image transforms. A single-media transform accepts Binary, LargeBinary, BinaryView, a URI, or a `df.media_ref` v1 field. Binary data stays inline. URIs and media references use the session's resolver. `image_grid` takes a List, LargeList, or FixedSizeList of these media types. The image transforms support JPEG and supported 8-bit PNG inputs.

| Transform                                       | Options                                                                                                                                                                                                                 |
| ----------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `image_crop(media, x, y, w, h[, options_json])` | `coord_mode` is `pixel` (default) or `normalized` in `[0, 1]`. `clamp` defaults to `true`. `max_edge` bounds the resized crop's longest side. `output_format` defaults to `preserve`.                                   |
| `image_grid(images, cols[, options_json])`      | Positive `cols` sets the column count. `cell_max_edge` defaults to 384 pixels, `gap_px` to zero, `padding_rgb` to black, and `output_format` to `jpeg`. NULL items leave empty cells. The canvas limit is 64 Mi pixels. |
| `image_transcode(media[, options_json])`        | `output_format` defaults to `preserve` and `max_edge` bounds the longest side. With `preserve`, an image already within the bound keeps its original bytes after validation.                                            |

Image transforms accept `jpeg`, `png`, or `preserve` for `output_format` and `jpeg_quality` from 1 to 100 (default 85). Crop and transcode keep the selected image size by default. The transforms accept constant JSON options and `inflight_limit` (default 4). The `on_error` modes are `raise`, `log`, `ignore`, and `envelope`. The aliases `fail` and `null` map to `raise` and `ignore`. `mp4_clip` also accepts NULL for omitted options. `envelope` exposes row diagnostics as `df.ai_error<Binary>`. When used as an input to `vlm()` or `embed()`, a failed envelope produces a NULL inference result and skips the provider request. Queries with an `LlmNode` or a media transform extension use the AI session's extension planner even when the builder inherited a custom planner.

```bash
cargo nextest run --locked --cargo-profile ci -p datafusion-ai --lib -E 'test(mp4::clip::tests)'
cargo nextest run --locked --cargo-profile ci -p datafusion-ai --features session,http --test media_transforms
cargo nextest run --locked --cargo-profile ci -p datafusion-ai --features session,http --test video_http
```

## AI object store range coalescing

### Resolver behavior before SQL integration

`ObjectStoreMediaResolver::resolve_batch` groups nonempty bounded ranges by store instance (`Arc` pointer identity) and object path, then sorts by start offset. It merges overlapping or nearby reads while the gap is at most 1 MiB and the combined span is at most 16 MiB by default. `with_coalesce_limits` sets both thresholds in bytes. A zero span disables coalescing. The requested `max_bytes` applies to each reference. Results retain the original order and eligible ranges share the merged response's byte buffer. Each range independently checks its ETag and uses the store's content type or the reference's MIME type. Failed or mismatched spans and ineligible ranges fall back to `resolve` in input order.

Separate `Arc` instances for the same backing store create distinct groups. `MediaTransformExec` calls `resolve` per reference within each row, so its SQL path does not use coalescing yet.

### SQL executor integration

The row media preparation shared by `MediaTransformExec` and `LlmExec` calls `MediaResolver::resolve_batch` before image transforms or provider dispatch. This enables coalescing for `image_grid`, multi-image `vlm`, multimodal `embed`, and media `rerank`. Eligible consecutive references within a row are submitted together when the resolver guarantees exact bounded reads and the item and row budgets permit it. The default trait implementation still resolves each reference in order.

`ObjectStoreMediaResolver::resolve_batch` first groups nonempty bounded ranges by URI route (scheme and authority) and decoded object `Path`. It uses `Arc::ptr_eq` to validate the store binding for every reference in a group. Different routes can share a read if they resolve to the same store instance for that path. References whose store equivalence cannot be established use individual reads.

Within each group, the resolver sorts ranges by offset and merges overlapping or nearby reads. The default maximum gap is 1 MiB and maximum span is 16 MiB. `with_coalesce_limits` sets both thresholds in bytes. A zero span disables coalescing. The requested `max_bytes` applies to each reference. Results retain input order and slices can share the merged response's byte buffer. Each range checks its own ETag and uses the store's content type or the reference's MIME type. Failed or mismatched spans and ineligible ranges fall back to individual resolution in input order.

```bash
cargo nextest run --locked --cargo-profile ci -p datafusion-ai --no-default-features --features runtime --test media_batch
```

## AI byte microbatching and reranking

`max_batch_bytes` applies to vision with media, multimodal embedding, and text or media reranking. It accepts integer byte counts from 1 byte to 256 MiB and defaults to 16 MiB. The executor counts the UTF-8 bytes of row text and the media bytes after resolution and any image transcode. Each rerank request counts its common query once. This is an input payload budget before transport encoding. The executor seals a batch at the effective row or byte limit and reuses the prepared row that would exceed the remaining room in the next request. A row larger than the whole budget follows `on_error`. With `envelope`, the row gets a non-retryable error and other rows continue.

Within one input record batch, rerank groups rows with identical query strings for the same model and options. Each request respects its row cap, including the provider's limit, and the byte budget. NULL query or candidate rows skip inference, and the executor restores results to input row order. The backend must return one result per document and scores must be finite Float32 values. The HTTP backend requires exactly one index in the range `0..document_count` for each document. It restores index order, rejects missing, duplicate and out-of-range indices, and reports invalid scores as row errors. The IPC backend uses `row_id` coverage for the same alignment.

```bash
cargo nextest run --locked --cargo-profile ci -p datafusion-ai --features session,http --test media_batch_exec --test microbatch_http
```

## AI Arrow IPC over Unix domain sockets

On Unix, the `runtime` feature exposes `datafusion_ai::llm::{ArrowIpcBackend, ArrowIpcConfig, ArrowIpcConnectionReuse}`. Register `ArrowIpcBackend::try_new(ArrowIpcConfig::new(socket_path))` with the provider registry and select it with the SQL `provider` option.

`df-ai-ipc-v1` uses an 18-byte big-endian header. Bytes 0–7 are ASCII `DF-AIIPC`, bytes 8–9 are UInt16 version `1`, bytes 10–13 are the UInt32 UTF-8 JSON metadata length, and bytes 14–17 are the UInt32 Arrow stream length. The request metadata carries `task_kind`, `model`, `options_json`, `response_schema`, and `request_id`. Replies use a zero metadata length. Each peer checks the header lengths before buffering the payload. Arrow streams default to a 64 MiB limit per direction with a configurable maximum of 256 MiB. Metadata is capped at 1 MiB.

The request schema is `row_id: UInt32`, `prompt: Utf8`, nullable `candidate: Utf8`, and `media: List<Struct<bytes: Binary, mime_type: Utf8, uri: Utf8?>>`. Media list items are non-null and contain the raw bytes and MIME type. The response schema starts with non-null `row_id: UInt32` followed by nullable `text: Utf8`, `embedding: FixedSizeList<Float32, D>`, `score: Float32`, `error_code: Utf8`, `error_message: Utf8`, `input_tokens: UInt64`, and `output_tokens: UInt64`. The embedding dimension `D` is the requested dimension for embed and zero for other tasks. Both lists use a non-null child field named `item`. Each peer checks for continuation markers, an explicit end marker, and uncompressed record batches with fixed schemas and no dictionaries. Replies must contain each request `row_id` exactly once. Rust restores input order and classifies and sanitizes row errors before applying the SQL error policy.

Each attempt uses one socket with a default 30-second Rust transport deadline across connect, write, and read. SQL applies its own attempt timeout and the sidecar has its own deadline. Cancellation or dropping the SQL stream closes the socket and returns executor permits. The sidecar cancels its inference coroutine when it observes a disconnect.

Start the CPU Echo backend with Python 3.10 or newer. The sidecar itself uses only the standard library and `pyarrow`. An application can implement `ArrowIpcGpuServer.infer_batch(meta, table)` for its own model. Use a private socket directory. See the [sidecar usage and protocol guide](../crates/ai/python/README.md).

```bash
socket_dir=$(mktemp -d)
python3 -B crates/ai/python/gpu_sidecar.py "$socket_dir/ai.sock"
```

The SQL tests start their own Echo sidecar. They explicitly skip if `python3` or `pyarrow.ipc` is unavailable.

```bash
python3 -B -m unittest discover -s crates/ai/python -p test_gpu_sidecar.py -v
cargo nextest run --locked --cargo-profile ci -p datafusion-ai --no-default-features --features runtime --lib -E 'test(llm::ipc::tests)'
cargo nextest run --locked --cargo-profile ci -p datafusion-ai --features session --test arrow_ipc --test media_batch_exec -E 'binary(arrow_ipc) | test(ipc::ipc_)'
```

### AI limitations

- IPC defaults to one row per request for chat, vision, and text-only embed. Explicitly increasing `batch_size` for these interfaces shares request-level errors across the batch.
- IPC request `media.uri` is always NULL because `ResolvedMedia` carries no source URI.
- `mp4_clip` loads the full media before remuxing and accepts self-contained, non-fragmented MP4 with a restricted edit list.
- `image_grid` caps the canvas at 64 Mi pixels.
- Coalescing requires route and object path agreement or a proven store alias on the same path. If `Arc::ptr_eq` cannot establish store equivalence the references are resolved individually.

## Business UDF

Run the Dist all-features gate and the Arrow IPC gate. The local business
sidecar harness checks pinned code and signatures, typed results and NULLs,
byte limits, disconnect cancellation and process reuse. Use an actual
`dist-worker` built with `business-udf,lake` for the SDK and Lance fixture
replay. See the [business sidecar setup and replay](../crates/ai/python/BUSINESS_UDF.md).

## Evidence

Start from a clean checkout with Bash, Git, GNU coreutils and `jq` on PATH. Store evidence outside the checkout. Use a separate lane name per command and a fresh output directory for a rerun.

```bash
evidence_dir="${XDG_STATE_HOME:-$HOME/.local/state}/datafusion-multimodal/evidence/my-task"
scripts/verify-changed-crates.sh HEAD~1 "$evidence_dir"
```

`df-ci` is an optional internal build runner. Set `DF_CI=1` to use it when it is installed and set `DF_CI_BIN` to its executable if it is outside PATH. To capture a single local check, pass the command to the evidence script.

```bash
scripts/evidence.sh --name ai-contract --output-dir "$evidence_dir" -- \
  cargo nextest run --locked --cargo-profile ci -p datafusion-ai --no-default-features --test contract
```

In the PR, record each command, exit code and evidence manifest or artifact path. Record the reason for every applicable check that did not run, including TODO targets, unavailable fixtures and nightly scope. For randomized runs, include the seed, case count and replay command.

`df-evidence-v1` captures the tested Git revision, dirty status, exact argument vector, Cargo feature flags and build profile, UTC start time, duration, host tool versions and notes. `nextest_profile` records the nextest runner profile separately. Cargo settings describe direct invocations, invocations prefixed with `env`, and a single literal Cargo command passed to `df-ci run --command`. Use `--notes` for fixture, image or environment details outside the argument vector.

Check the log against its SHA-256 from the manifest directory.

```bash
revision=$(git rev-parse HEAD)
cd "$evidence_dir"
jq -r '.artifacts[] | "\(.sha256)  \(.path)"' "ai-contract-$revision.json" | sha256sum --check
```

A failed command leaves its log and returns its exit code. A moved revision or an unexpected dirty tree prevents publication of a manifest. `--allow-dirty` marks local diagnostic evidence `source_dirty: true` if edits are present.

## Candidate-constrained Lance recall

Build `dist-worker` with `--features lake,s3`. Call `dist-worker semantic-search`
with a single `df-lance-candidate-search-v1` JSON request on stdin. The command
writes one JSON receipt after all lanes finish and the candidate Parquet object
set is revalidated.

```json
{
  "protocol": "df-lance-candidate-search-v1",
  "dataset": "/fixture/frames.lance",
  "lance_version": 1,
  "candidate_parquet_uri": "/fixture/candidates/",
  "candidate_row_count": 3,
  "max_metadata_rows": 10000,
  "queries": [
    {
      "vector": [1, 0, 0],
      "top_k": 10,
      "camera_types": [1],
      "max_distance": 0.5
    }
  ]
}
```

Use local paths or S3 URIs with process-local object store settings. Supply a
task-owned Parquet directory containing `trip_id` (Int64), `month` (Utf8),
`start_trip_ts_sec` (Int64) and `end_trip_ts_sec` (Int64), in that order. Time
ranges include both endpoints. Omit `lance_version` to pin latest once for the
whole request. Use a positive `max_metadata_rows` to fail the whole command
when the scanner emits more metadata rows than allowed. Lance can read ahead
in storage pages, so this is a logical row budget.

The receipt identifies the dataset, pinned manifest path/version and the
candidate object set. Intervals are merged by trip and month without expanding
them into seconds. The scanner projects frame metadata with a month gate.
It fetches embeddings by pinned Lance row ID in batches of up to 4,096 rows
after exact trip, month, time and camera eligibility checks. It uses the
Lance Dot kernel on fixed-size Float16 or Float32 embeddings, with the query
cast to the stored element type. Each of 1–8 lanes returns up to its Top-K
distinct PKs in ascending raw distance, then ascending PK. Returned rows
include source bag identity, camera and frame timestamps. The receipt reports
logical metadata rows, vector rows/batches, and per-lane hits. Space scales
with the number of candidate ranges and the sum of lane Top-K bounds.

This command works on unindexed Lance snapshots. It has no Bloom stage,
approximate index or fragment-local truncation. It is a separate entry point
from the indexed retrieval table functions.

```bash
cargo nextest run --locked --cargo-profile ci -p datafusion-dist \
  --features lake,s3 --test worker -E 'test(semantic::)'
```

## Shuffle and local DAG

Run the generated-fixture suite with each feature combination.

```bash
cargo nextest run --locked --cargo-profile ci -p datafusion-dist --test shuffle_dag
cargo nextest run --locked --cargo-profile ci -p datafusion-dist --features ai --test shuffle_dag
cargo nextest run --locked --cargo-profile ci -p datafusion-dist --all-features --test shuffle_dag
```

### SQL input dialect

Pass `input_dialect="spark"` or `input_dialect="starrocks"` to `run_stage`,
`run_dag` or `replay_dlq` in the Python SDK. The worker SQL commands accept the
same values through `--input-dialect`. Omit the argument or pass `ansi` to use
the existing DataFusion parser. It uses ANSI string quoting (`'O''Brien'`)
and accepts DataFusion array literals such as `[1, 2]`.

The Spark and StarRocks modes accept backtick identifiers and backslash-escaped
ordinary strings (`'O\'Brien'`). Double quotes delimit ordinary strings in those
modes. Spark unescapes doubled backticks within a name. StarRocks removes those
backticks. The parser passes literal values and `CAST` expressions to DataFusion's
planner. Its types and cast execution rules apply. Spark `ARRAY(...)` is
accepted alongside bracket literals. The Spark mode uses the default Spark
ordinary string escape rules. Spark raw strings and per-session Spark parser
settings are outside this input surface.

The worker uses DataFusion's array length and extrema, Map and Struct field
access, and `cosine_distance`. Cosine distance is NULL for equal-width vectors
with a zero norm, including two empty vectors, or a NULL vector or element.
Unequal widths are an execution error. In Spark mode, `arrays_overlap` returns
true on a shared non-NULL element, false for an empty input paired with a
non-NULL array, and NULL for a miss between nonempty arrays containing a NULL
element. A NULL input array returns NULL. Spark `array_contains` returns NULL
for a NULL input or for a miss when an array element is NULL. StarRocks mode
matches NULL elements to one another and returns false for a miss, while a
NULL array still yields NULL. The worker encodes the input-specific predicates
as versioned physical expressions.

A `LEFT SEMI JOIN` exposes left-side columns to the surrounding query. Put a
right-side condition in `ON` or in an explicitly filtered right-side subquery.
Column resolution rejects an out-of-scope reference in `WHERE`.

### Segmented shuffle

Each map attempt concatenates its nonempty Arrow IPC bucket streams in bucket order.
`ShuffleWriteOptions::max_segment_bytes` defaults to 64 MiB and accepts 512 bytes
through 5 GiB. `max_put_bytes` caps each payload and defaults to 128 MiB. A PUT cap
below 512 bytes permits one object per attempt. Larger attempts use up to 65,536
objects in `attempts/split-<16hex>-attempt-<4hex>/shuffle-<4hex>.arrow`. An attempt
that fits in one PUT writes `shuffle.arrow`, including a zero-byte attempt.
The sink spills encoded buckets above `buffer_bytes` and assembles at most one
segment payload at a time. Every object uses a single create-only PUT and an
identical retry verifies the existing bytes. A failed PUT can leave earlier segments
to be retried or collected. The sink returns a checkpoint only after every PUT succeeds.

The coordinator verifies the length and SHA-256 of each accepted object and
publishes `SHUFFLE_MANIFEST.json` after all winners arrive. New manifests with one
object per winner use v1. A manifest with segmented winners uses v2 and can also
reference v1 checkpoints. A segmented checkpoint records ordered objects and each
bucket's ordered slices, with slice offsets relative to their objects and the row
count on the last slice. Both the bucket and its slices carry checksums.

A worker authenticates the manifest digest and checks the object's size, the
requested bytes and the bucket checksum. It presents the slices in order to Arrow
IPC so a message can span storage objects. IPC metadata row totals are checked
before emitting the first batch. Empty buckets make zero range requests. The HTTP
request concurrency bound applies across readers, and a cursor can retain the
fetched slices for its bucket while other streams advance.

### Shuffle and DAG garbage collection

`gc-stage --output-root <root> [--dry-run]` accepts a finalized stage or a run
containing stages as immediate children or under `stages/<fingerprint>/`. Exactly
one `STAGE_MANIFEST.json` or `SHUFFLE_MANIFEST.json` identifies each finalized stage.
GC validates all discovered stages and checks local paths for symlink escapes
before deletion starts. Parquet stages collect `data.parquet` and `dlq.parquet`
orphan attempt objects. Shuffle stages also collect `shuffle.arrow` and canonical
`shuffle-<4hex>.arrow` orphan attempt objects. Winners, manifests, markers and
`_replay/` are preserved. GC skips unknown names, noncanonical attempt IDs and
nested attempt files. After deletion, GC reads back Parquet outputs and
authenticates the shuffle manifest it validated during preflight.

The report includes `stage_count`. Counts and byte totals cover all processed stages.
Candidate paths are relative to the stage for single-stage runs and relative to
the supplied root for runs that process multiple stages.

### Lake plan errors for S3

Dist reports validated DataFusion `Plan` reasons on S3 datasets with the operation
and dataset path. The reason must fit the 256-byte ASCII allowlist and pass checks
for URL schemes, encoded URL components and credential markers. Unsafe reasons
return the `Plan` category alone.

### Local DAG execution

The local runner leases one output partition per task. Hash join reducers bind both
matching buckets. Collect-left joins read a shared build materialization. When a join
emits deferred build rows, a probe gather allows one task to finalize the visited
build rows. The runner disables scan work stealing and detaches optimizer-pushed
runtime filters whose producer state would otherwise span independently decoded tasks.

A registered non-speculatable map operator gets its own stage with one attempt per
task. Downstream retries use only committed manifests. Supply a fresh object-store
prefix for each invocation. A create-only `DAG_RUN_STARTED` marker prevents a second
invocation from re-executing a partially completed run under that prefix.
