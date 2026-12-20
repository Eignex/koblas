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

Koblas implements dense double-precision BLAS Levels 1–3 for Kotlin Multiplatform
directly on DoubleArray windows. Every routine works without a native library.
Matrix containers, factorizations and solvers belong to consumers.

## Setup

Add the dependency to your JVM or commonMain source set.

```kotlin
implementation("com.eignex:koblas:<version>")
```

Supported: JDK 17+, Android API 24+, Linux x64/arm64, Windows x64, macOS arm64, and iOS arm64 devices and simulators.
See [engine selection](#engine-selection) to enable JVM SIMD or a host BLAS library.

## Usage

Koblas follows BLAS conventions for column-major matrices, strided vectors and in-place updates.
The leading dimension (lda) is the stride from one column to the next, measured in elements.
Matrix entry A(i, j) sits at `offset + i + j * lda` and vector entry i at `offset + i * stride`.

When porting Fortran BLAS code, use zero-based offsets and indices. For example, iamax returns
the index of an element with the largest absolute value, or -1 if the vector is empty.

The vector offset always points to the first element visited. To read a vector backwards,
start at its last element and use a negative stride.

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

When beta is zero, routines overwrite the destination without reading its previous values.
Transpose flags work without copying. Invalid windows throw DimensionMismatch before any writes.

Koblas handles overlapping inputs and outputs for copies, AXPY and matrix operations.
For rotations and swaps, copy partially overlapping inputs first. Concurrent calls need separate destinations.

Results can vary across engines, and routines do not check for singularity.

## Java

Use Koblas.getDefault() or an explicit engine such as KoblasEngine.getScalar().
Java callers must pass all parameters, including offsets, strides and leading dimensions.

```java
import com.eignex.koblas.Koblas;

double[] a = new double[] {2.0, 1.0, 1.0, 3.0};
double[] x = new double[] {3.0, 5.0};
double[] y = new double[2];
Koblas.getDefault().gemv(2, 2, 1.0, a, x, 0.0, y, false, 0, 2, 0, 1, 0, 1);
```

## Engine selection

The default engine (owned) uses portable Kotlin or SIMD without loading a native library.
Android (Java 17 bytecode) and iOS use portable Kotlin with no native setup.

On desktop JDK 25+, enable the Vector API with `--add-modules=jdk.incubator.vector`.
HotSpot normally enables C2, its optimizing compiler, which can turn vector operations into SIMD instructions.
With C2 disabled, the Vector API still works but can allocate more memory and run slower than scalar Kotlin.

Set KOBLAS_ENGINE to scalar, simd, auto or a vendor name (accelerate, onemkl, openblas, aocl or armpl).
The JVM flag `-Dkoblas.engine=<name>` takes precedence. For individual calls, use KoblasEngine.select(name).

Auto uses an installed LP64 BLAS library for large workloads when available.
For native calls on JDK 25+, pass
`--enable-native-access=ALL-UNNAMED` on the classpath or `--enable-native-access=com.eignex.koblas` on the module path.

## Architecture

Koblas validates array windows before dispatching each call. A native library can handle the whole
operation. Otherwise, Level 1 uses vector kernels and Levels 2 and 3 share Kotlin code for traversing
and packing matrix blocks. Scalar and SIMD kernels perform the arithmetic.
