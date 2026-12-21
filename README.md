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

Koblas implements dense double-precision BLAS (Levels 1 to 3) in Kotlin Multiplatform directly on
DoubleArray windows, with both compact contiguous overloads and strided or submatrix views. Matrix
containers, factorizations and solvers are left to consumers.

Every routine runs in Kotlin by default using portable scalar loops and JDK 25 Vector API SIMD on
desktop JVM, without bundling native binaries or loading a host library. For large workloads,
optional bindings can call an installed LP64 CBLAS library (Accelerate, oneMKL, OpenBLAS, AOCL or
ArmPL) when enabled.

> [!NOTE]
> The Vector API is still incubating. When it leaves incubation, that JDK version will become the
> minimum for SIMD, while scalar Kotlin stays on JDK 17+ (including Android). No user changes will
> be needed.

## Setup

Koblas is published to Maven Central for JVM, Android and Kotlin/Native targets. Add the dependency
to your JVM or commonMain source set:

```kotlin
implementation("com.eignex:koblas:<version>")
```

Supported targets include JDK 17+, Android API 24+, Linux x64/arm64, Windows x64, macOS arm64, and
iOS arm64 devices and simulators. See [engine selection](#engine-selection) to enable JVM SIMD or a
host BLAS library.

## Usage

Calls go through the shared koblas engine or any KoblasEngine instance you select. Following standard
BLAS conventions, matrices are column-major, vectors can be strided or reversed, and outputs are
updated in place.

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

## Java

Java callers access the same API through static helpers on Koblas and KoblasEngine. Use
Koblas.getDefault() for the shared engine, or pick an explicit one such as KoblasEngine.getScalar(),
KoblasEngine.getOwned() or KoblasEngine.getAuto(). Compact overloads handle contiguous zero-offset
arrays, while windowed overloads accept explicit offsets, strides and leading dimensions.

```java
import com.eignex.koblas.Koblas;

double[] a = new double[] {2.0, 1.0, 1.0, 3.0};
double[] x = new double[] {3.0, 5.0};
double[] y = new double[2];
Koblas.getDefault().gemv(2, 2, 1.0, a, x, 0.0, y);
```

## Engine selection

Koblas selects an execution engine at startup, or per call through KoblasEngine. By default it stays
on the owned Kotlin and SIMD kernels without touching any host library.

| Engine | Implementation | Host library |
| --- | --- | --- |
| owned (default) | Kotlin scalar and JDK 25 SIMD | Not loaded |
| scalar | Portable Kotlin on all targets | Not loaded |
| simd | JDK 25 Vector API SIMD with scalar tails | Not loaded |
| auto | Installed LP64 CBLAS with owned fallback | If available |
| accelerate, onemkl, openblas, aocl, armpl | Named LP64 CBLAS with owned fallback | Required |

Android (Java 17 bytecode) and iOS run the default owned engine with no native setup. On desktop
JDK 25+, pass `--add-modules=jdk.incubator.vector` to enable Vector API SIMD. HotSpot's C2
optimizing compiler turns those vector operations into SIMD instructions; if C2 is disabled, the
Vector API still works but can allocate more memory and run slower than scalar Kotlin.

To choose a different startup engine, set KOBLAS_ENGINE or `-Dkoblas.engine=<name>` (the JVM
property takes precedence), or call KoblasEngine.select(name) in code. When using a host library on
JDK 25+, also pass `--enable-native-access=ALL-UNNAMED` on the classpath or
`--enable-native-access=com.eignex.koblas` on the module path.

## Architecture

Every routine follows the same path: validate the array windows first, then dispatch to the fastest
backend suited to the problem size.

To avoid SIMD setup or native call overhead on small inputs, Koblas uses fixed per-operation size
thresholds measured for each platform to choose between scalar Kotlin, SIMD kernels and any
configured host library. When a host library is selected, it handles the whole call. Otherwise,
Level 1 routines run directly on vector kernels, while Levels 2 and 3 share portable Kotlin
traversal and block packing over reusable bounded scratch buffers.

| Level | Routines | Execution |
| --- | --- | --- |
| Level 1 (vector-vector) | dot, nrm2, asum, iamax, scale, axpy, copy, swap, rot | Scalar or SIMD vector kernels |
| Level 2 (matrix-vector) | gemv, symv, ger, syr, syr2, trsv, trmv | Shared Kotlin traversal over scalar or SIMD panel kernels |
| Level 3 (matrix-matrix) | gemm, gemmt, symm, syrk, syr2k, trsm, trmm | Shared Kotlin block packing over scalar or SIMD product and triangular kernels |
