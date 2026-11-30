// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use datafusion::arrow::array::{
    BooleanArray, FixedSizeListArray, LargeStringArray, StringArray,
};
use datafusion::arrow::datatypes::Float32Type;
use datafusion_lake::index_build::DistanceType;
use lance::table::format::ManifestBuildConfig;
use lance_table_runtime::commit::{CommitHooks, write_manifest_file};

use super::backfill_tests::copy_directory;
use super::*;
use crate::dag::execute_job;

const TEXT: &str = "rain storm";
const PARAMS: &str = "'items','embedding','[1,0]'";
const CAMERA: &str = "'camera = ''front'''";
const K: usize = 4;

struct Item(i32, Option<&'static str>, Option<[f32; 2]>, &'static str);

const ROWS: &[Item] = &[
    Item(90, Some("rear"), Some([1.0, 0.0]), "rain"),
    Item(91, Some("front"), Some([1.0, 0.0]), "rain"),
    Item(20, Some("front"), Some([1.5, 0.5]), "rain"),
    Item(19, Some("front"), Some([1.5, 0.5]), "rain"),
    Item(31, Some("front"), Some([2.0, 1.0]), "rain rain rain rain"),
    Item(32, Some("front"), Some([2.0, -1.0]), "field forest storm"),
    Item(33, Some("rear"), Some([1.0, 0.0]), "rain"),
    Item(34, None, Some([1.0, 0.0]), "rain"),
    Item(42, Some("front"), None, "rain rain"),
    Item(43, Some("front"), Some([4.0, -1.0]), "field"),
    Item(44, Some("rear"), Some([1.0, 0.0]), "rain"),
    Item(45, Some("front"), Some([3.0, 3.0]), "forest"),
    Item(50, Some("front"), Some([0.5, -0.5]), "sun"),
    Item(51, Some("front"), Some([0.5, 0.5]), "sun"),
    Item(52, Some("front"), Some([5.0, -1.0]), "field"),
    Item(53, Some("rear"), Some([1.0, 0.0]), "rain"),
];

fn items_batch(rows: &[Item]) -> Result<RecordBatch> {
    let embedding = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        rows.iter().map(|row| row.2.map(|vector| vector.map(Some))),
        2,
    );
    Ok(RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from_iter_values(rows.iter().map(|row| row.0))) as _,
        ),
        (
            "camera",
            Arc::new(StringArray::from_iter(rows.iter().map(|row| row.1))) as _,
        ),
        (
            "is_key_frame",
            Arc::new(BooleanArray::from_iter(
                rows.iter().map(|row| row.1.map(|camera| camera == "front")),
            )) as _,
        ),
        ("embedding", Arc::new(embedding) as _),
        (
            "caption",
            Arc::new(StringArray::from_iter_values(rows.iter().map(|row| row.3))) as _,
        ),
        (
            "caption_large",
            Arc::new(LargeStringArray::from_iter_values(
                rows.iter().map(|row| row.3),
            )) as _,
        ),
    ])?)
}

async fn create_dataset(path: &Path, metric: DistanceType) -> Result<()> {
    let uri = path.to_str().unwrap();
    let table = InsertBuilder::new(uri)
        .with_params(&WriteParams {
            mode: WriteMode::Create,
            max_rows_per_file: 4,
            enable_stable_row_ids: metric == DistanceType::Dot,
            ..Default::default()
        })
        .execute(vec![items_batch(ROWS)?])
        .await?;
    let fragments = table.get_fragments();
    assert_eq!(fragments.len(), 4);
    if metric == DistanceType::Dot {
        assert!(table.manifest().uses_stable_row_ids());
    }
    let updated = fragments
        .into_iter()
        .next()
        .unwrap()
        .extend_deletions([1])
        .await?
        .unwrap();
    CommitBuilder::new(&table)
        .execute(Transaction::new(
            table.version_id(),
            Operation::Delete {
                updated_fragments: vec![updated.into()],
                deleted_fragment_ids: Vec::new(),
                predicate: "id = 91".into(),
            },
            None,
        ))
        .await?;
    Ok(())
}

fn build_index(path: &Path, column: &str, kind: &str, options: &[&str]) -> Result<u64> {
    let output: Value = serde_json::from_slice(&successful(
        worker()
            .args(["build-lance-index", "--dataset"])
            .arg(path)
            .args(["--column", column, "--kind", kind])
            .args(options)
            .output()?,
    ))?;
    Ok(output["dataset_version"].as_u64().unwrap())
}

fn plan(directory: &Path, binding: &str, sql: &str, shards: usize) -> Command {
    let mut command = worker();
    command
        .args([
            "plan-dag",
            "--sql",
            sql,
            "--lance-table",
            binding,
            "--workers",
        ])
        .arg(shards.to_string())
        .arg("--output-root")
        .arg(directory.join("output"))
        .arg("--out")
        .arg(directory.join("dag.json"));
    command
}

fn binding(path: &Path, version: Option<u64>) -> String {
    let uri = Url::from_file_path(path).unwrap();
    match version {
        Some(version) => format!("items={uri}#version={version}"),
        None => format!("items={uri}"),
    }
}

fn prepare(directory: &Path, binding: &str, sql: &str, shards: usize) -> Result<Value> {
    fs::create_dir(directory)?;
    successful(plan(directory, binding, sql, shards).output()?);
    Ok(serde_json::from_slice(&fs::read(
        directory.join("dag.json"),
    )?)?)
}

fn fetch(directory: &Path, spec: &Value, shard_count: usize) -> Result<Vec<Value>> {
    let stages = spec["dag"]["stages"].as_array().unwrap();
    let tasks = stages
        .iter()
        .map(|stage| stage["task_count"].as_u64().unwrap())
        .collect::<Vec<_>>();
    if shard_count == 1 {
        assert_eq!(tasks[0], 1);
    } else {
        assert_eq!(&tasks[..2], [shard_count as u64, 1]);
    }
    let result = execute_job(&directory.join("dag.json"), spec)?;
    let root = Url::parse(result["output_root"].as_str().unwrap())?;
    let rows = query_stage(&root.to_file_path().unwrap(), "SELECT * FROM data")?;
    assert_eq!(result["manifest"]["output_rows"], rows.len());
    Ok(rows)
}

fn vector_oracle(metric: DistanceType) -> Vec<(i32, f32)> {
    let mut rows: Vec<_> = ROWS
        .iter()
        .enumerate()
        .filter_map(|(pos, row)| {
            let [x, y] = row.2?;
            if row.0 == 91 || row.1 != Some("front") {
                return None;
            }
            let distance = match metric {
                DistanceType::L2 => (x - 1.0).powi(2) + y.powi(2),
                DistanceType::Cosine => 1.0 - x / (x.powi(2) + y.powi(2)).sqrt(),
                DistanceType::Dot => 1.0 - x,
                _ => unreachable!(),
            };
            Some((pos, row.0, distance))
        })
        .collect();
    rows.sort_by(|left, right| left.2.total_cmp(&right.2).then(left.0.cmp(&right.0)));
    rows.into_iter()
        .map(|(_, id, distance)| (id, distance))
        .collect()
}

fn assert_ranks(rows: &[Value], expected: &[(i32, Option<f32>, f32)]) {
    assert_eq!(rows.len(), expected.len(), "{rows:?}");
    for (row, (id, distance, score)) in rows.iter().zip(expected) {
        assert_eq!(row["id"], *id, "{rows:?}");
        let actual = row["_distance"].as_f64().map(|raw| raw as f32);
        match (actual, distance) {
            (Some(actual), Some(distance)) => {
                assert!(
                    (actual - distance).abs() <= 1e-6,
                    "{row:?} expected {distance}"
                );
            }
            (None, None) => (),
            _ => panic!("unexpected distance in {row:?}, expected {distance:?}"),
        }
        assert_eq!(row["_score"].as_f64().unwrap() as f32, *score, "{row:?}");
    }
}

#[tokio::test]
async fn sharded_vector_sql_matches_exhaustive_ivf_flat_oracle() -> Result<()> {
    let dir = tempdir()?;
    for (name, metric) in [
        ("l2", DistanceType::L2),
        ("cosine", DistanceType::Cosine),
        ("dot", DistanceType::Dot),
    ] {
        let path = dir.path().join(format!("{name}.lance"));
        create_dataset(&path, metric).await?;
        let version = build_index(
            &path,
            "embedding",
            "vector",
            &["--metric", name, "--num-partitions", "2"],
        )?;
        let pinned = binding(&path, Some(version));
        let sql = format!(
            "SELECT id, _distance, _score FROM vector_search({PARAMS}, {K}, {CAMERA})"
        );
        let expected = vector_oracle(metric)
            .into_iter()
            .take(K)
            .enumerate()
            .map(|(rank, (id, distance))| {
                (id, Some(distance), (1.0 / (61 + rank) as f64) as f32)
            })
            .collect::<Vec<_>>();
        for workers in [1, 4] {
            let job = dir.path().join(format!("{name}-{workers}"));
            let spec = prepare(&job, &pinned, &sql, workers)?;
            let rows = fetch(&job, &spec, workers)?;
            assert_ranks(&rows, &expected);
            println!("{name} snapshot={version} shards={workers} result={rows:?}");
        }
        if metric == DistanceType::Dot {
            let job = dir.path().join("dot-threshold");
            let sql = format!(
                "SELECT id, _distance, _score FROM vector_search({PARAMS}, 4, NULL, -3)"
            );
            let spec = prepare(&job, &pinned, &sql, 4)?;
            assert_ranks(
                &fetch(&job, &spec, 4)?,
                &[(52, Some(-4.0), 1.0 / 61.0), (43, Some(-3.0), 1.0 / 62.0)],
            );
        }
        if metric == DistanceType::Cosine {
            let zero = sql.replace("[1,0]", "[0,0]");
            assert_failure(
                &plan(dir.path(), &pinned, &zero, 4).output()?,
                "nonzero query",
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn search_prefilter_is_before_top_k_and_the_dag_reopens_the_pinned_version()
-> Result<()> {
    let dir = tempdir()?;
    let path = dir.path().join("items.lance");
    create_dataset(&path, DistanceType::L2).await?;
    let latest = binding(&path, None);
    let vector = format!("SELECT id, _distance, _score FROM vector_search({PARAMS}, 2)");
    assert_failure(
        &plan(dir.path(), &latest, &vector, 4).output()?,
        "Required Lance index",
    );
    let version = build_index(&path, "embedding", "vector", &["--num-partitions", "2"])?;
    let fts = format!("SELECT id FROM hybrid_search({PARAMS}, 'caption', 'rain', 2)");
    assert_failure(
        &plan(dir.path(), &latest, &fts, 4).output()?,
        "Required Lance index",
    );
    let dimension = vector.replace("[1,0]", "[1,0,0]");
    assert_failure(
        &plan(dir.path(), &latest, &dimension, 4).output()?,
        "does not match index dimension",
    );
    let unsupported = vector.replace(", 2)", ", 2, 'camera LIKE ''fro%''')");
    assert_failure(
        &plan(dir.path(), &latest, &unsupported, 4).output()?,
        "not implemented",
    );
    let malformed = format!("{}#version=0", latest);
    assert_failure(
        &plan(dir.path(), &malformed, &vector, 4).output()?,
        "positive dataset version",
    );

    let candidate = "'camera = ''front'' AND id IN (50,51)'";
    let prefilter = format!(
        "SELECT id, camera, _distance, _score FROM vector_search({PARAMS}, 2, {candidate}, 0.5)"
    );
    let before = dir.path().join("planned-before-append");
    let before_spec = prepare(&before, &latest, &prefilter, 4)?;
    let outside = dir.path().join("outer-where");
    let outside_spec = prepare(
        &outside,
        &latest,
        &format!("{vector} WHERE id IN (50,51)"),
        4,
    )?;
    assert!(fetch(&outside, &outside_spec, 4)?.is_empty());
    let tie = dir.path().join("boundary-tie");
    let tie_spec = prepare(
        &tie,
        &latest,
        &format!(
            "SELECT id, _distance, _score FROM vector_search({PARAMS}, 2, {CAMERA}, 0.5)"
        ),
        4,
    )?;
    assert_ranks(
        &fetch(&tie, &tie_spec, 4)?,
        &[(20, Some(0.5), 1.0 / 61.0), (19, Some(0.5), 1.0 / 62.0)],
    );
    let strict = dir.path().join("threshold");
    let strict_spec = prepare(&strict, &latest, &prefilter.replace("0.5", "0.49"), 4)?;
    assert!(fetch(&strict, &strict_spec, 4)?.is_empty());

    let appended = InsertBuilder::new(path.to_str().unwrap())
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        })
        .execute(vec![items_batch(&[Item(
            50,
            Some("front"),
            Some([1.0, 0.0]),
            "rain",
        )])?])
        .await?;
    assert_eq!(appended.version_id(), version + 1);
    assert_failure(
        &plan(dir.path(), &latest, &prefilter, 4).output()?,
        "does not cover snapshot",
    );
    let before_rows = fetch(&before, &before_spec, 4)?;
    assert_eq!(
        before_rows
            .iter()
            .map(|row| row["camera"].as_str())
            .collect::<Vec<_>>(),
        [Some("front"), Some("front")]
    );
    assert_ranks(
        &before_rows,
        &[(50, Some(0.5), 1.0 / 61.0), (51, Some(0.5), 1.0 / 62.0)],
    );
    let explicit = dir.path().join("explicit-version");
    let explicit_spec =
        prepare(&explicit, &binding(&path, Some(version)), &prefilter, 4)?;
    assert_eq!(fetch(&explicit, &explicit_spec, 4)?, before_rows);
    println!(
        "pin before append={version}, latest={}, replay result={before_rows:?}",
        appended.version_id()
    );
    Ok(())
}

fn lexical_oracle(prefilter: bool) -> Vec<i32> {
    let corpus = ROWS.iter().filter(|row| row.0 != 91).collect::<Vec<_>>();
    let count = corpus.len() as f64;
    let avg_len = corpus
        .iter()
        .map(|row| row.3.split_whitespace().count())
        .sum::<usize>() as f64
        / count;
    let terms: Vec<_> = TEXT
        .split_whitespace()
        .map(|term| {
            let docs = corpus
                .iter()
                .filter(|row| row.3.split_whitespace().any(|token| token == term))
                .count() as f64;
            let inverse_frequency = (1.0 + (count - docs + 0.5) / (docs + 0.5)).ln();
            (term, inverse_frequency)
        })
        .collect();
    // The BM25 corpus is the same before and after candidate filtering.
    let mut scores = corpus
        .into_iter()
        .enumerate()
        .filter_map(|(pos, row)| {
            if prefilter && row.1 != Some("front") {
                return None;
            }
            let len = row.3.split_whitespace().count() as f64;
            let norm = 1.2 * (0.25 + 0.75 * len / avg_len);
            let score: f64 = terms
                .iter()
                .map(|(term, inverse_frequency)| {
                    let freq = row
                        .3
                        .split_whitespace()
                        .filter(|token| token == term)
                        .count() as f64;
                    inverse_frequency * (2.2 * freq / (freq + norm))
                })
                .sum();
            (score > 0.0).then_some((pos, row.0, score))
        })
        .collect::<Vec<_>>();
    scores.sort_by(|left, right| right.2.total_cmp(&left.2).then(left.0.cmp(&right.0)));
    scores.into_iter().map(|(_, id, _)| id).collect()
}

async fn publish_segmented_fixture(dataset: &Path, dir: &Path) -> Result<u64> {
    let original = Table::open(dataset.to_str().unwrap()).await?;
    fs::create_dir_all(dataset.join("_indices"))?;
    let mut segments = Vec::new();
    for (name, delete) in [("first", vec![2, 3]), ("last", vec![0, 1])] {
        let path = dir.join(name);
        copy_directory(dataset, &path)?;
        let table = Table::open(path.to_str().unwrap()).await?;
        CommitBuilder::new(&table)
            .execute(Transaction::new(
                table.version_id(),
                Operation::Delete {
                    updated_fragments: vec![],
                    deleted_fragment_ids: delete,
                    predicate: "fixture fragments".into(),
                },
                None,
            ))
            .await?;
        build_index(&path, "embedding", "vector", &["--num-partitions", "2"])?;
        build_index(&path, "caption_large", "fts", &[])?;
        let built = Table::open(path.to_str().unwrap()).await?;
        let metadata = built.load_index_metadata().await?;
        assert_eq!(metadata.len(), 2);
        for mut segment in metadata.iter().cloned() {
            assert_eq!(segment.fragment_bitmap.as_ref().unwrap().len(), 2);
            let index_dir = PathBuf::from("_indices").join(segment.uuid.to_string());
            copy_directory(&path.join(&index_dir), &dataset.join(index_dir))?;
            // Both copies share original data files and fragment IDs. These
            // segments were trained only on the listed live fragments.
            segment.dataset_version = original.version_id();
            segments.push(segment);
        }
    }
    // Install the four physical index artifacts into the fixture through
    // Lance's manifest writer, with the same schema, fragment IDs and row IDs.
    let store = original.object_store(None).await?;
    let handler = original.commit_handler();
    let base = original.versions_dir().parent().unwrap();
    let mut manifest = original.manifest().clone();
    manifest.version += 1;
    manifest.transaction_file = None;
    manifest.transaction_section = None;
    write_manifest_file(
        &store,
        handler.as_ref(),
        &base,
        &mut manifest,
        Some(segments),
        &ManifestBuildConfig::default(),
        original.manifest_location().naming_scheme,
        None,
        false,
        CommitHooks::default(),
    )
    .await
    .map_err(lance::Error::from)?;
    let indexed = original.checkout_version(manifest.version).await?;
    assert_eq!(indexed.load_index_metadata().await?.len(), 4);
    Ok(indexed.version_id())
}

#[tokio::test]
async fn sharded_bm25_and_vector_results_fuse_from_global_ranks() -> Result<()> {
    let dir = tempdir()?;
    let metric = DistanceType::L2;
    let text = lexical_oracle(true);
    let vector = vector_oracle(metric);
    assert!(text.len() > K);
    assert!(text.contains(&42), "fixture must exercise text-only hits");
    let mut expected = Vec::new();
    for row in ROWS {
        let vector_rank = vector.iter().take(K).position(|&(id, _)| id == row.0);
        let text_rank = text.iter().take(K).position(|&id| id == row.0);
        let score = vector_rank.map_or(0.0, |rank| 1.0 / (61 + rank) as f64)
            + text_rank.map_or(0.0, |rank| 2.0 / (61 + rank) as f64);
        if score > 0.0 {
            let distance = vector_rank.map(|rank| vector[rank].1);
            expected.push((row.0, distance, score));
        }
    }
    // The fixture is in row-ID order. Stable sort preserves the row ID tie-break.
    expected.sort_by(|left, right| right.2.total_cmp(&left.2));
    let expected = expected
        .into_iter()
        .take(K)
        .map(|(id, distance, score)| (id, distance, score as f32))
        .collect::<Vec<_>>();
    for (layout, segmented) in
        [("one-index-segment", false), ("two-index-segments", true)]
    {
        let path = dir.path().join(format!("{layout}.lance"));
        create_dataset(&path, metric).await?;
        let version = if segmented {
            publish_segmented_fixture(&path, dir.path()).await?
        } else {
            build_index(&path, "embedding", "vector", &["--num-partitions", "2"])?;
            build_index(&path, "caption", "fts", &[])?
        };
        let pinned = binding(&path, Some(version));
        let column = if segmented {
            "caption_large"
        } else {
            "caption"
        };
        let sql = format!(
            "SELECT id, _distance, _score FROM hybrid_search({PARAMS}, '{column}', '{TEXT}', {K}, 60, 1.0, 2.0, 'is_key_frame')"
        );
        for workers in [1, 4] {
            let job = dir.path().join(format!("hybrid-{layout}-{workers}"));
            let spec = prepare(&job, &pinned, &sql, workers)?;
            let rows = fetch(&job, &spec, workers)?;
            assert_ranks(&rows, &expected);
            assert!(
                rows.iter()
                    .any(|row| row["id"] == 42 && row["_distance"].is_null())
            );
            println!(
                "hybrid {layout} snapshot={version} shards={workers} text_oracle={text:?} result={rows:?}"
            );
        }
        // Omit the prefilter, covering the scanner's implicit fragment mask path.
        let unfiltered = lexical_oracle(false);
        let sql = format!(
            "SELECT id FROM hybrid_search({PARAMS}, '{column}', '{TEXT}', 1, 60, 0.01, 10.0)"
        );
        let job = dir.path().join(format!("hybrid-unfiltered-{layout}"));
        let spec = prepare(&job, &pinned, &sql, 4)?;
        assert_eq!(fetch(&job, &spec, 4)?, [json!({"id": unfiltered[0]})]);
    }
    Ok(())
}
