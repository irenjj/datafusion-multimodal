<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# Distributed Lake fixtures

These synthetic tables were written with the pinned Lance and Paimon Rust writers. Copy a fixture to a temporary location before changing its files or building an index.

- `lance` pins version 2 of a V2 dataset with three fragments. The deletion vectors hide IDs 81 and 15. The visible IDs are 5, 7, 9, 16, 33, 42 and 88. Rows carry a two-dimensional embedding and a caption for IVF-Flat and BM25 tests.
- `paimon` is an append-only table partitioned by `part`. Snapshot 1 contains IDs 7 and 9 in partition `a`, and 42 and 43 in `b`. Snapshot 2 adds ID 99 in `c`. The manifest lists, schema and Parquet files are fixture payloads shared by the Rust and Python tests.
