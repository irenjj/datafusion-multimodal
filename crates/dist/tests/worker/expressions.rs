// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use serde_json::{Value, json};
use tempfile::tempdir;

use super::{Result, input_files, query_stage, successful, worker};

#[test]
fn array_predicates_and_literals_survive_stage_transport() -> Result<()> {
    let dir = tempdir()?;
    let input = dir.path().join("input");
    input_files(&input)?;
    let table = format!("t={}", input.display());
    for (dialect, sql, expected) in [
        (
            "spark",
            r#"SELECT `in``put`.id AS `row_id`,
                      arrays_overlap(array(id, NULL), array(7)) AS hit,
                      arrays_overlap(array(id, NULL), array(cast(NULL AS BIGINT))) AS nulls,
                      arrays_overlap(array(NULL), array(NULL)) AS untyped_nulls,
                      arrays_overlap(array(id, NULL), array()) AS empty,
                      array_contains(array(id, NULL), 7) AS contains_value,
                      CAST('O\'Brien' AS STRING) AS `au``thor`, "a\\b" AS path,
                      '\u4e2d' "\101" AS unicode_value
               FROM t AS `in``put`"#,
            vec![
                json!({"row_id": 7, "hit": true, "nulls": null, "untyped_nulls": null, "empty": false,
                       "contains_value": true, "au`thor": "O'Brien", "path": "a\\b", "unicode_value": "中A"}),
                json!({"row_id": 11, "hit": null, "nulls": null, "untyped_nulls": null, "empty": false,
                       "contains_value": null, "au`thor": "O'Brien", "path": "a\\b", "unicode_value": "中A"}),
            ],
        ),
        (
            "starrocks",
            r#"SELECT `id` AS `row_id`, arrays_overlap([id, NULL], [CAST(NULL AS BIGINT)]) AS hit,
                      array_contains([id, NULL], CAST(NULL AS BIGINT)) AS contains_null,
                      array_contains([id], CAST(NULL AS BIGINT)) AS misses_null,
                      CAST('O\'Brien' AS STRING) AS `au``thor`, "a\\b" AS path,
                      'a''c\f' AS escaped
               FROM t"#,
            vec![
                json!({"row_id": 7, "hit": true, "author": "O'Brien", "path": "a\\b", "contains_null": true, "misses_null": false, "escaped": "a'cf"}),
                json!({"row_id": 11, "hit": true, "author": "O'Brien", "path": "a\\b", "contains_null": true, "misses_null": false, "escaped": "a'cf"}),
            ],
        ),
        (
            "ansi",
            "SELECT \"id\" AS row_id, 'O''Brien' AS author FROM t",
            vec![
                json!({"row_id": 7, "author": "O'Brien"}),
                json!({"row_id": 11, "author": "O'Brien"}),
            ],
        ),
    ] {
        let output = dir.path().join(dialect);
        let manifest: Value = serde_json::from_slice(&successful(
            worker()
                .args([
                    "run-local",
                    "--table",
                    &table,
                    "--sql",
                    sql,
                    "--input-dialect",
                    dialect,
                ])
                .arg("--output-root")
                .arg(&output)
                .output()?,
        ))?;
        assert_eq!(manifest["output_rows"], 2, "{dialect}");
        assert_eq!(manifest["splits"].as_array().unwrap().len(), 2, "{dialect}");
        assert_eq!(
            query_stage(&output, "SELECT * FROM data ORDER BY row_id")?,
            expected,
            "{dialect}"
        );
    }
    Ok(())
}
