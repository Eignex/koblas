#!/usr/bin/env bash
# Print a lab request so the caller can inspect it or add placement tags at submission.
set -euo pipefail

if (( $# < 4 || $# > 6 )); then
  echo "usage: pair.sh PLATFORM/ARCH CASE_OR_OPERATION_OR_FILE BASE_REF CANDIDATE_REF [BASE_MODE [CANDIDATE_MODE]]" >&2
  exit 2
fi
platform=${1%/*}
arch=${1#*/}
baseline=${5:-jvm-owned}
candidate=${6:-$baseline}
case "$1" in
  linux/x86_64) native=native-linux-x64 ;;
  linux/arm64) native=native-linux-arm64 ;;
  mac/arm64) native=native-mac-arm64 ;;
  windows/x86_64) native=native-windows-x64 ;;
  windows/arm64|mac/x86_64) native= ;;
  *) echo "Unsupported platform or architecture: $1" >&2; exit 2 ;;
esac
manifest=bench
if [[ $baseline == native* || $candidate == native* ]]; then
  [[ -n $native ]] || { echo "No Native build for $1" >&2; exit 2; }
  manifest=$native
fi
# The inventory may only exist on the requested refs.
workload=$2
case "$workload" in
  cases=*) key=cases; workload=${workload#cases=} ;;
  */*|*.*) key=cases ;;
  *+*) key=case ;;
  *) key=operation ;;
esac
jq -n --arg platform "$platform" --arg arch "$arch" --arg key "$key" --arg workload "${workload:?}" \
  --arg a "${3:?}" --arg b "${4:?}" --arg am "$baseline" --arg bm "$candidate" \
  --arg manifest "koblas-bench/lab/$manifest.json" '{
    name: ("koblas-ab-" + $platform + "-" + $arch), repository: "Eignex/koblas",
    repeats: 3, repeatOrder: "pass",
    configs: [{label: "baseline", ref: $a, "param.mode": $am},
              {label: "candidate", ref: $b, "param.mode": $bm}],
    bench: {manifest: $manifest, request: {parameters:
      {platform: $platform, arch: $arch, ($key): $workload}
    }}
  }'
