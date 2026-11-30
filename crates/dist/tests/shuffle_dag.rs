// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

#[path = "shuffle_dag/shuffle.rs"]
mod shuffle;

#[path = "shuffle_dag/dag.rs"]
mod dag;

#[path = "shuffle_dag/integration.rs"]
mod integration;

#[path = "shuffle_dag/relations.rs"]
mod relations;

#[path = "shuffle_dag/store.rs"]
mod store;

#[path = "shuffle_dag/wire.rs"]
mod wire;

#[cfg(feature = "ai")]
#[path = "shuffle_dag/ai.rs"]
mod ai;
