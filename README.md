<p align="center">
  <a href="https://eignex.com/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Eignex/.github/refs/heads/main/profile/banner-white.svg">
      <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Eignex/.github/refs/heads/main/profile/banner.svg">
      <img alt="Eignex" src="https://raw.githubusercontent.com/Eignex/.github/refs/heads/main/profile/banner.svg" style="max-width: 100%; width: 22em;">
    </picture>
  </a>
</p>

# Koblas

[![Maven Central](https://img.shields.io/maven-central/v/com.eignex/koblas.svg?label=Maven%20Central)](https://central.sonatype.com/artifact/com.eignex/koblas)
[![Build](https://github.com/eignex/koblas/actions/workflows/build.yml/badge.svg)](https://github.com/eignex/koblas/actions/workflows/build.yml)
[![codecov](https://codecov.io/gh/eignex/koblas/branch/main/graph/badge.svg)](https://codecov.io/gh/eignex/koblas)
[![License](https://img.shields.io/github/license/eignex/koblas)](https://github.com/eignex/koblas/blob/main/LICENSE)

Koblas implements [dense double-precision BLAS Levels 1–3](koblas/module.md) for Kotlin Multiplatform
directly on `DoubleArray` windows. Every routine works without a native library.
Matrix containers, factorizations and solvers belong to consumers.

## Setup

Add the dependency to your JVM or `commonMain` source set:

```kotlin
implementation("com.eignex:koblas:<version>")
```

Supported: JDK 17+, Android API 24+, Linux x64/arm64, Windows x64, macOS arm64, and iOS arm64 devices and simulators.
See [engine selection](#engine-selection) to enable JVM SIMD or a host BLAS library.

## Usage

Matrices are column-major: `A(i, j)` sits at `offset + i + j * lda`. Vectors address entry `i` at
`offset + i * stride` with positive or negative strides. Every routine accepts optional offsets, strides and
leading dimensions so submatrices and strided slices work without copying:

```kotlin
import com.eignex.koblas.koblas

// Column-major 2x2 matrices
val a = doubleArrayOf(2.0, 1.0, 1.0, 3.0)
val b = doubleArrayOf(1.0, 0.0, 0.0, 1.0)
val x = doubleArrayOf(3.0, 5.0)
val y = DoubleArray(2)

koblas.gemv(2, 2, 1.0, a, x, 0.0, y)                           // y = a * x
val squaredLength = koblas.dot(2, x, x)                        // Level 1 reduction
val reversedDot = koblas.dot(2, x, x, yOffset = 1, yStride = -1)

// Multiply into a 2x2 submatrix starting at row 1, column 2 of a 5x5 buffer
val parent = DoubleArray(25)
koblas.gemm(
    m = 2, n = 2, k = 2,
    alpha = 1.0, a = a, transposeA = false,
    b = b, transposeB = false,
    beta = 0.0, c = parent,
    cOffset = 1 + 2 * 5, ldc = 5,
)
```

With `beta == 0.0`, routines overwrite the destination window without reading its prior contents; transpose flags
operate without copying. Every call validates window bounds before writing (throwing `DimensionMismatch` when
out of range) and stages overlapping inputs and destinations when needed. Concurrent calls need separate mutable
destinations. Operations follow standard BLAS numerical contracts without promising bit-for-bit agreement across
engines or scanning for singularity.

## Java and mobile

From Java, call `Koblas.getDefault()` (or an explicit engine such as `KoblasEngine.getScalar()`) and pass all
parameters including offsets, strides and leading dimensions:

```java
import com.eignex.koblas.Koblas;

double[] a = new double[] {2.0, 1.0, 1.0, 3.0};
double[] x = new double[] {3.0, 5.0};
double[] y = new double[2];
Koblas.getDefault().gemv(2, 2, 1.0, a, x, 0.0, y, false, 0, 2, 0, 1, 0, 1);
```

Android uses the same dependency with Java 17 bytecode support and minimum API level 24, running the portable
implementation with no NDK setup. iOS uses the `commonMain` dependency with `iosArm64()` and `iosSimulatorArm64()`
targets and needs no external numerical library.

## Engine selection

The shared `koblas` engine defaults to `owned`. Set `KOBLAS_ENGINE` or use the JVM property
`-Dkoblas.engine=<name>`, which takes precedence.

| Name | Behavior |
| --- | --- |
| `owned` | Chooses between scalar and SIMD kernels by workload size without looking up host libraries. |
| `scalar` | Uses portable Kotlin for every call. |
| `simd` | Requires JVM SIMD support. Falls back to scalar kernels for unsupported operations. |
| `auto` | Uses the first compatible host library above measured size thresholds and `owned` otherwise. |
| `accelerate`, `onemkl`, `openblas`, `aocl`, `armpl` | Uses the named library for every routine it exports and portable Kotlin for the rest. |

For SIMD, use desktop JDK 25+ with C2 compilation and `--add-modules=jdk.incubator.vector`.
For host acceleration, install an LP64 library (32-bit BLAS indices) on the system library path.
On JDK 25+, also pass `--enable-native-access=ALL-UNNAMED` on the classpath or
`--enable-native-access=com.eignex.koblas` on the module path.

Unknown or unavailable settings fail during initialization, before any assignment. To set the default in
code, assign `koblas = KoblasEngine.scalar` before library calls or concurrent work begin. To choose an
engine for individual calls, use `KoblasEngine.select(name)` without changing the default.

## Quick local timings

Run `./gradlew :koblas:microbench --args="dot 4096 owned"` to time the packaged JVM library.
Choose `dot`, `sum`, `asum` or `nrm2`, a vector length and an [engine](#engine-selection).
This development check prints a median after warmup. Use [paired lab runs](koblas-bench/README.md)
to compare revisions or architectures.

## Architecture

`KoblasEngine` validates windows and stages overlapping inputs before dispatch. Level 1 calls go
directly to vector kernels or a host library. Levels 2 and 3 either delegate the whole call to
`HostBlas` or use shared Kotlin schedules. The schedules handle traversal, packing and block-sized
scratch buffers. Scalar and SIMD kernels implement the arithmetic through `KernelSet`.

[`:koblas:verifyKernelBoundaries`](jvm-bytecode/README.md) checks that schedules stay independent
of engine and host selection and that JVM vector helpers are inlined.
