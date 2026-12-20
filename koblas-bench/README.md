# Koblas A/B benchmarks

Compare two revisions or engines on the same hardware through [Eignex Lab](https://lab.eignex.com).
Run a separate job for each architecture. The lab runs both arms of each workload and repetition
on one worker in one attempt. Other rows may use different eligible workers.

## Run a pair

Run from the repository root with `jq` and the maintained `lab` client. Both refs must be pushed
and support this adapter. [pair.sh](lab/pair.sh) prints a request without submitting it.

```bash
# Compare two revisions of the owned JVM engine on AVX-512 workers.
koblas-bench/lab/pair.sh linux/x86_64 dot+4096+uniform main my-branch > pair.json
job=$(lab run --tags 'simd:avx512' pair.json | jq -er .id) &&
  lab wait "$job" && lab cases "$job" --paired

# Compare scalar and SIMD on the same revision, across all GEMM cases on ARM64.
koblas-bench/lab/pair.sh linux/arm64 gemm main main jvm-scalar jvm-simd > arm.json
lab run arm.json

# Compare two Native revisions on Apple silicon.
koblas-bench/lab/pair.sh mac/arm64 dot+4096+uniform main my-branch native > mac.json
lab run mac.json
```

The arguments are platform/architecture, workload, baseline ref, candidate ref and optionally
one mode for both arms or two separate modes. The default is `jvm-owned`.

| Runtime | Modes |
| --- | --- |
| JVM | `jvm-owned`, `jvm-scalar`, `jvm-simd`, `jvm-auto`, `jvm-auto-no-simd`, `jvm-vendor-openblas` |
| Kotlin/Native | `native` (portable), `native-auto`, `native-vendor-openblas` |

Replace `openblas` with an [installed vendor](../README.md#engine-selection) such as `accelerate` on macOS.
An unavailable exact engine fails. A vendor without an entry point for the workload is
skipped without a timing. JVM vendor timings include array transfers.

## Choose hardware

The adapter requires the requested platform and architecture on every row. JVM and Native
support `linux/x86_64`, `linux/arm64`, `mac/arm64` and `windows/x86_64`. The JVM also accepts
`windows/arm64` and `mac/x86_64`. Linux ARM64 Native binaries are cross-compiled on Linux x64.
The lab runs each revision's own executable. JVM measurements use JDK 25.

Omit `--tags` for automatic placement within the selected platform and architecture.
Use `lab capacity show | jq '.pools[].tags'` to see cloud pool capabilities. All requested tags
must match. A CPU family can span many machines. A specific machine needs a unique eligible
worker label. The lab reserves `local` and `!cloud` for scheduled and reference jobs.
A supported build target still needs compatible workers.

## Choose work and read results

Pass one shape such as `gemm+65x17x129+uniform+transA=T` or an operation name from
[cases.txt](cases.txt). The adapter also accepts a repository-relative `cases` file with an
optional `operation` filter. Use identical input bytes on both revisions.

The request uses three paired passes. Each JVM arm runs two JMH forks, each with five warmups
and five measurement iterations of 200 ms. Native uses five warmups and five calibrated batches.
Override `warmups`, `samples`, `target-ms`, JVM `forks` or `case-timeout` (default 300 seconds)
as strings under `bench.request.parameters`. Keep timing controls equal across revisions.

```bash
lab cases "$job" --json | jq -c '{arm, problem, repeat, host, status,
  timing: .record.metrics, details: .record.details}'
```

Compare `median_ns` within each accepted pair. A candidate/baseline ratio below one means
the candidate was faster. Inspect raw samples, timing boundaries, CPU and provider in
`details`. The engine name alone cannot establish that a size used SIMD. `run.log` retains
the runner output, including vendor and thread evidence. Keep failed attempts separate.
