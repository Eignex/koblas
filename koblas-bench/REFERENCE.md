# Benchmark reference

Start with the [README](README.md) for commands, target names and reading results. This page covers the
settings and timing boundaries that matter when comparing results. Full options are in `capture-report.sh --help`.

## Capture settings

Use `--targets` to select implementations and `--cases` to select a workload file. `--operation` filters
that file; `--suite sweep` selects its opt-in sizes and requires an operation. Vendor targets need a
compatible installed library; the [engine guide](../BACKENDS.md) covers setup.

`--warmups` discards initial repetitions, `--samples` sets measured repetitions, and `--target-ms` sets
the time budget per repetition. `--forks` controls JVM forks. `--rounds` repeats the capture with rotating
target order; give repeated captures a new output directory. `--jvm-gc` and `--jvm-heap` fix collector and
heap; direct Gradle runs select the JDK with `-Pbench.javaVersion` or `-Pbench.expectedJavaHome`, and
`KOBLAS_BENCH_PROFILE_GC=true` retains JMH allocation measurements in target logs.

For local Linux captures, `--cpu spread` picks a lightly loaded allowed core; `--cpu auto` picks the
first allowed core. Pinning does not reserve it, and unexplained changes in controls prevent attributing
a timing difference to the code.

Windows captures run in Git Bash with JDK 25 and matching vendor DLLs on PATH, without CPU pinning.
Native Linux ARM64 captures need an executable cross-built on x64 with
`:koblas-bench:linkReleaseExecutableLinuxArm64`, passed with `--native-executable`.

## Cases

[Cases](cases.txt) use `operation+dimensions+fixture[+option=value...]`. Untagged cases belong to
`default`; `+suite=sweep` is opt-in. Compare identical case options: shape, transpose, sparse support
and reset policy all change the work being timed. Sparse matrix cases carry `mode=oneshot`, which times
the whole call.

- Ordinary mutating cases commonly include destination reset. `timing=arithmetic` excludes it where supported.
- `axpy-unit` accumulates with alpha one without a timed reset; ordinary `axpy` uses a nonunit multiplier and includes reset.
- `ger-shrinking` and `ger-window-shrinking` report a batch of `n - 1` updates, excluding matrix reset and factorization work.
- GEMM's `workspace=retained` reuses scratch; `layout=borrowed` uses offsets and padded storage.
- Indexed cases call the selected engine's kernel windows. Column cases (`spdot-column`, `spaxpy-column`, `spscatter-column`) pass a CSC column view to the public operation, and their `-raw` twins time the same window through the kernel.
- Dense vector cases accept `stride=2`, `stride=-1` and `stride=-2`; omitted stride means contiguous owned arrays.

Kernel timings do not establish an end-to-end solver speedup. For exact boundaries, see
[Dense.kt](src/commonMain/kotlin/com/eignex/koblas/bench/Dense.kt),
[Sparse.kt](src/commonMain/kotlin/com/eignex/koblas/bench/Sparse.kt) and
[ShrinkingRankUpdate.kt](src/commonMain/kotlin/com/eignex/koblas/bench/ShrinkingRankUpdate.kt).

An engine row's `actual_kernel` names the selected engine and operation, not the body a given size reached.
A default engine that loaded a native library records its path, version and thread evidence in
`metadata.txt`. JVM vendor timings include array transfers.

## Lab captures

Use the authenticated API at lab.eignex.com through the maintained lab client. The standard manifest is
[lab/bench.json](lab/bench.json); build its JVM adapter with `./gradlew :koblas-bench:prepareLabBenchmark`.
A request identifies `repository: "Eignex/koblas"` and passes this object as `bench`:

```json
{
  "manifest": "koblas-bench/lab/bench.json",
  "request": {
    "parameters": {
      "targets": "jvm-scalar,jvm-simd",
      "cases": "koblas-bench/cases-reductions.txt",
      "rounds": "3"
    }
  }
}
```

Each selected workload becomes one paired case. [LabAdapter.kt](src/jvmMain/kotlin/com/eignex/koblas/bench/LabAdapter.kt)
lists the accepted parameters. `sweep-profile=status-v4` selects the bounded status inventory;
`extended-v2` selects its broader superset. Retired profiles are rejected. Profiles also work
without `status-sweep=true` for ordinary paired captures with explicit engines and timing settings. Keep the
status flag for fixed-control `jvm-owned` regression metrics. Do not combine a profile with `cases`.
Windows workers need Git Bash or an absolute `KOBLAS_BASH`.
For bounded calibration rows, `case-timeout` sets the lab deadline in seconds, up to 7,200; it leaves the
capture's warmup and sampling protocol unchanged. Ordinary captures default to 7,200 seconds. Status
sweeps retain their fixed 60-second deadline and reject an override.

The [calibration manifest](lab/calibration.json) prepares the grids `generateCalibrationGrids` writes under
`koblas-bench/build/calibration/`. Set `cases` to `training.txt` or `holdout.txt` for JVM, or
`native-training.txt` or `native-holdout.txt` for Native; `native-timing.txt` is a small subset for comparing
timing protocols. Use [the macOS manifest](lab/calibration-macos.json) for Accelerate and
[the Linux ARM64 manifest](lab/calibration-linux-arm64.json), which cross-builds on x64, for ARM workers.
The same manifests prepare vendor comparisons. Native executables are built once during preparation, and
measured rows never invoke Gradle.

### Recalculate engine cutoffs

Capture one backend on the intended host; this example prepares Linux x64 Native comparisons:

```bash
./gradlew :koblas-bench:prepareLabCalibration :koblas-bench:tuneEngine \
  --args="--capture --runtime native --backend onemkl --cpu * --native-executable koblas-bench/build/bin/linuxX64/releaseExecutable/koblas-bench.kexe --output /tmp/native-cutoffs"
```

The tool reports measured extent, work and layout cutoffs in `cutoffs.tsv`, with target provenance and
paired measurements in `evidence.json`. Review these against the direct predicates in
[EngineTuning.kt](../koblas/src/commonMain/kotlin/com/eignex/koblas/internal/engine/EngineTuning.kt), then rebuild
and capture disjoint holdouts through `native-auto` or `jvm-auto`, or `jvm-owned` for an owned vector
fit, which keeps a host library from hiding its cutoffs. Use `--runtime jvm` for
transfer-inclusive tuning, `--backend jvm-simd` for owned vector tuning, or repeated `--results PATH`
arguments to refit fetched captures. Each fit measures one backend; automatic selection uses one host vendor.

JVM vendor fits default to `--baseline jvm-owned`, comparing against the faster of scalar and SIMD.
Use `--baseline jvm-scalar` to tune calls without SIMD, or `--baseline jvm-simd` for that exact fallback.
The evidence records the baseline and holdout validation reuses it. A vector report can include
`maximum_rows` when consecutive cache-sized wins lose again at streaming sizes; a single isolated
winning size does not establish such a region. Scalar-baseline validation measures
`jvm-auto-no-simd`, an opt-in target that launches automatic selection without the Vector API module.
It still enables native access and can load installed vendors. `jvm-auto` continues to enable SIMD.

For a vendor that ordinary `auto` does not choose on the measurement host, the opt-in
`jvm-auto-<vendor>-no-simd` target offers only that vendor to the same production automatic selector.
It represents the policy on a compatible host where that vendor is the available library; it does not
claim to be the current host's ordinary default. It keeps measured size cutoffs and scalar fallback,
whereas `<vendor>-jvm` calls the vendor directly. For example, compare
`jvm-scalar,jvm-auto-openblas-no-simd` with `--libraries openblas`. Validate its fetched holdouts with
`--engine-target jvm-auto-openblas-no-simd --engine-name auto-openblas`; the target must match the
training vendor and scalar fallback. No application selection setting is added.
Confirm chosen cutoffs with paired old/new automatic-engine runs using identical harness code.
The JIT can compile exact-engine and automatic-engine calls differently.

The coarse [JVM fallback grid](lab/cases-jvm-fallback-tuning.txt) covers vector and matrix–vector calls.
Use [its manifest](lab/jvm-fallback-tuning.json) for JVM-only lab preparation; it does not build Native
executables. OpenBLAS and Accelerate need only the ordinary `bench.json` preparation; the JVM vendor
manifest also downloads the pinned oneMKL package and needs `curl`, `sha256sum` and `dpkg-deb`.
Keep scalar, SIMD and the vendor together in every row so either baseline can be fitted
from the same accepted attempt.

Validate the rebuilt engine by its reported name:

```bash
./gradlew :koblas-bench:tuneEngine \
  --args="--validate-results /tmp/holdouts --training /tmp/native-cutoffs --engine-name auto-onemkl --runtime native --output /tmp/validated-cutoffs"
```

Validation checks engine identity, disjoint cases, provider reach and paired ratios. Keep reports and
measurement data outside the repository.

### Score lab comparisons

The scripts under [lab](lab) read fetched job directories and need only Bash and awk:

```bash
# Ratio of jvm-simd to openblas per case, paired within each pass and weighted equally over CPU models.
koblas-bench/lab/compare.sh results/run-1 jvm-simd openblas >run-1.txt
# Several jobs: pool their cases in one directory so the weighting spans all of them.
mkdir -p pooled && cp -r results/run-1/cases pooled/run-1 && cp -r results/run-2/cases pooled/run-2
koblas-bench/lab/compare.sh pooled jvm-simd openblas >pooled.txt
# Win or lose per routine and size band.
koblas-bench/lab/score.sh openblas pooled.txt
```

One lab pool can mix CPU models whose ratios differ, so `compare.sh` weighs each model equally. `median.sh`
combines comparisons without that weighting; use it only for runs on one CPU model.

To compare a variant, put it and its base in one job as `configs` arms with `repeats` of at least 3 and pass
the arm's label as the fourth argument to `compare.sh`, which then reads only rows in which every arm finished.
`score.sh` documents its size bands and the Accelerate coprocessor exemption.
