#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
# SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

set -euo pipefail

if (( $# != 2 )); then
    printf 'Usage: scripts/verify-changed-crates.sh BASE_REVISION OUTPUT_DIR\n' >&2
    exit 2
fi

base=$(git rev-parse --verify --end-of-options "$1^{commit}")
root_dir=$(git rev-parse --show-toplevel)
output_dir=$2
df_ci_bin=${DF_CI_BIN:-df-ci}
failed=0
selected=0

run_cargo_gate() {
    local name=$1 command
    shift
    local -a argv=(cargo "$@")
    if [[ ${DF_CI:-0} == 1 ]]; then
        printf -v command '%q ' "${argv[@]}"
        argv=("$df_ci_bin" run --repo "$root_dir" --cat-logs --command "$command")
    fi
    scripts/evidence.sh --name "$name" --output-dir "$output_dir" -- "${argv[@]}" || failed=1
}

verify_crate() {
    local lane=$1 package=$2
    shift 2
    run_cargo_gate "$lane-clippy" clippy --locked -p "$package" "$@" --all-targets -- -D warnings
    run_cargo_gate "$lane-nextest" nextest run --locked --cargo-profile ci -p "$package" "$@"
}

shared=$(git diff --name-only "$base" HEAD -- Cargo.toml Cargo.lock .gitmodules rust-toolchain.toml submodules/datafusion)
for module in ai lake dist; do
    changed=$(git diff --name-only --no-renames "$base" HEAD -- "crates/$module/")
    if [[ -z $changed && -z $shared ]]; then
        continue
    fi
    case "$module" in
        ai)
            verify_crate ai-contract datafusion-ai --no-default-features
            verify_crate ai-http datafusion-ai --no-default-features --features runtime,http
            verify_crate ai-session datafusion-ai --all-features
            ;;
        *) verify_crate "$module" "datafusion-$module" --all-features ;;
    esac
    selected=1
done
if (( selected == 0 )); then
    printf 'No verification crate checks selected for %s..HEAD.\n' "$base"
fi
exit "$failed"
