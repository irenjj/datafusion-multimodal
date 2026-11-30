// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use datafusion::common::{Result, plan_err};
use datafusion::prelude::SessionContext;

pub(super) const CONFIG_ENV: &str = "DF_DIST_BUSINESS_UDF_CONFIG";

pub(super) fn build_session(
    builder: datafusion::execution::SessionStateBuilder,
) -> Result<SessionContext> {
    let Some(path) = std::env::var_os(CONFIG_ENV) else {
        return Ok(SessionContext::new_with_state(builder.build()));
    };
    #[cfg(not(feature = "business-udf"))]
    {
        let _ = (builder, path);
        plan_err!("{CONFIG_ENV} requires the business-udf feature")
    }
    #[cfg(feature = "business-udf")]
    {
        use std::io::Read;
        use std::path::Path;

        use datafusion::common::plan_datafusion_err;
        use datafusion_dist::business_udf::BusinessUdfRegistry;

        if !Path::new(&path).is_absolute() {
            return plan_err!("{CONFIG_ENV} requires an absolute manifest path");
        }
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .and_then(|file| file.take((1 << 20) + 1).read_to_end(&mut bytes))
            .map_err(|_| plan_datafusion_err!("Could not read {CONFIG_ENV} manifest"))?;
        BusinessUdfRegistry::from_json(&bytes)?.build_session(builder)
    }
}
