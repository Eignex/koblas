#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
pair=koblas-bench/lab/pair.sh

for host in linux/x86_64 linux/arm64 mac/arm64 windows/x86_64; do
  request=$("$pair" "$host" dot main feature jvm-owned native)
  jq -e --arg host "$host" '
    (.bench.request.parameters | (.platform + "/" + .arch == $host) and .operation == "dot") and
    ([.configs[].ref] == ["main", "feature"]) and
    ([.configs[]."param.mode"] == ["jvm-owned", "native"]) and
    (has("tags") | not)' <<<"$request" >/dev/null
  manifest=$(jq -er .bench.manifest <<<"$request")
  jq -e '.buildTasks | any(contains("linkReleaseExecutable"))' "$manifest" >/dev/null
done

"$pair" linux/x86_64 koblas-bench/cases.txt main feature |
  jq -e '.bench.request.parameters | .cases == "koblas-bench/cases.txt" and
    (has("operation") or has("case") | not)' >/dev/null
"$pair" linux/x86_64 cases=inventory main feature |
  jq -e '.bench.request.parameters.cases == "inventory"' >/dev/null

"$pair" linux/arm64 dot+4096+uniform main main jvm-scalar jvm-simd |
  jq -e '.bench.manifest == "koblas-bench/lab/bench.json" and
    .bench.request.parameters.case == "dot+4096+uniform"' >/dev/null
jq -e '.preparation.target.arch == "arm64" and
  (.preparation.requiredTags | index("arch:x86_64") != null)' koblas-bench/lab/native-linux-arm64.json >/dev/null
if "$pair" windows/arm64 dot main feature native >/dev/null 2>&1; then exit 1; fi
