# Koblas A/B benchmarks

Compare two revisions or engines on the same hardware through [Eignex Lab](https://lab.eignex.com).
Each job targets one platform and architecture: both arms of a workload and repetition run on the
same worker, while other cases or repeats may run on other eligible workers.

## Run a pair

Run from the repository root with jq and the lab CLI. Both refs must be pushed and support this
adapter. [pair.sh](lab/pair.sh) prints the request without submitting it.

```bash
# Compare two revisions of the owned JVM engine on AVX-512 workers.
koblas-bench/lab/pair.sh linux/x86_64 dot+4096+uniform main my-branch > pair.json
job=$(lab run --tags 'simd:avx512' pair.json | jq -er .id) &&
  lab wait "$job" && lab cases "$job" --paired

# Compare scalar and SIMD on the same revision across all GEMM cases on ARM64.
koblas-bench/lab/pair.sh linux/arm64 gemm main main jvm-scalar jvm-simd > arm.json
lab run arm.json

# Compare two Native revisions on Apple silicon.
koblas-bench/lab/pair.sh mac/arm64 dot+4096+uniform main my-branch native > mac.json
lab run mac.json
```

Arguments are platform/arch, workload, baseline ref, candidate ref, and optionally one mode for
both arms or two separate modes. The default mode is jvm-owned.

| Runtime | Modes |
| --- | --- |
| JVM | jvm-owned, jvm-scalar, jvm-simd, jvm-auto, jvm-auto-no-simd, jvm-vendor-openblas |
| Kotlin/Native | native (portable), native-auto, native-vendor-openblas |

Replace openblas with any [installed vendor](../README.md#engine-selection) such as accelerate on
macOS. Unavailable exact engines fail; vendors without an entry point for the workload are skipped
untimed. JVM vendor timings include array transfers.

## Hardware

JVM and Native support linux/x86_64, linux/arm64, mac/arm64 and windows/x86_64; JVM also supports
windows/arm64 and mac/x86_64. Linux ARM64 Native binaries cross-compile on Linux x86_64, and JVM
measurements run on JDK 25.

Omit `--tags` for automatic placement, or inspect pools with `lab capacity show | jq '.pools[].tags'`.
All requested tags must match. Targeting a single host requires a unique worker label, and `local`
and `!cloud` are reserved for scheduled and reference jobs.

## Workloads and results

Pass one case such as `gemm+65x17x129+uniform+transA=T`, an operation name from
[cases.txt](cases.txt), or a repository-relative cases file such as `koblas-bench/cases.txt`.
Use `cases=NAME` for a file without a directory or extension. To filter a file by operation, set
`bench.request.parameters.operation` in the generated request. Each case is verified against
the scalar engine before timing.

Requests run three paired passes: JVM uses two JMH forks with five warmup and five 200 ms
measurement iterations, and Native uses five warmups and five samples of at least 200 ms each.
Each Native sample combines calibrated batches until it reaches the target duration. Override
warmups, samples, target-ms, forks, or case-timeout (default 300 s) as strings under
bench.request.parameters, keeping them equal across revisions.

```bash
lab cases "$job" --json | jq -c '{arm, problem, repeat, host, status,
  timing: .record.metrics, details: .record.details}'
```

Compare median_ns within each pair (candidate/baseline below 1 is faster). For vectors,
details.provider identifies the selected kernel. For matrices it identifies the host library or
the scheduled kernel set (portable, jvm-simd, or mixed). A SIMD kernel set can use scalar kernels
for short windows and tails. Raw samples and timing boundaries are also in details. The run.log
file holds full runner output including host library and thread evidence.
