# Usage

Koblas provides double-precision dense BLAS Levels 1–3 directly over Kotlin `DoubleArray` windows.
Routines accept explicit dimensions, optional offsets, vector strides and column-major leading dimensions,
and write results into caller-supplied destination arrays.

See the [README](README.md) to add the dependency. The [engine guide](BACKENDS.md) explains optional
acceleration; every example here works without a native library.

## Vectors and matrices

Dense matrices use column-major storage: entry `A(i, j)` sits at `offset + i + j * lda`.
Vectors address entry `i` at `offset + i * stride`, supporting both positive and negative strides.

```kotlin
import com.eignex.koblas.koblas

// Column-major 2x2 matrices
val a = doubleArrayOf(2.0, 1.0, 1.0, 3.0)
val b = doubleArrayOf(1.0, 0.0, 0.0, 1.0)
val x = doubleArrayOf(3.0, 5.0)

val y = DoubleArray(2)
koblas.gemv(2, 2, 1.0, a, x, 0.0, y)

val product = DoubleArray(4)
koblas.gemm(2, 2, 2, 1.0, a, false, b, false, 0.0, product)

val squaredLength = koblas.dot(2, x, x)
val euclideanNorm = koblas.nrm2(2, x)
val absoluteSum = koblas.asum(2, x)
val total = koblas.sum(2, x)
val maxIndex = koblas.iamax(2, x)
```

GEMV computes `y = alpha * op(A) * x + beta * y` into `y`; GEMM computes `C = alpha * op(A) * op(B) + beta * C`
into `product`. Scaling uses `koblas.scale(n, alpha, x)`, and scaled addition uses `koblas.axpy(n, alpha, x, y)`.

## Submatrix windows and strided slices

Every routine accepts optional `offset`, `stride` and leading dimension (`lda`, `ldb`, `ldc`) parameters
so submatrices and strided slices work without copying:

```kotlin
// Multiply into a 2x2 submatrix starting at row 1, column 2 of a 5x5 column-major buffer
val parent = DoubleArray(25)
koblas.gemm(
    m = 2, n = 2, k = 2,
    alpha = 1.0, a = a, transposeA = false,
    b = b, transposeB = false,
    beta = 0.0, c = parent,
    cOffset = 1 + 2 * 5, ldc = 5,
)

// Reverse-strided vector dot product
val reversedDot = koblas.dot(2, x, x, yOffset = 1, yStride = -1)
```

With `beta == 0.0`, routines overwrite the destination window without reading its prior contents.
Transpose flags (`transpose`, `transposeA`, `transposeB`) operate on transposed views without allocating a
transposed copy.

Built-in routines validate window bounds before writing and handle overlapping inputs and destinations by
taking snapshots where needed. Direct vendor bindings have their own overlap rules. Concurrent calls need
separate mutable destinations.

Operations follow the usual BLAS numerical contracts. Different engines can round results differently;
bit-for-bit agreement is not promised. Shapes and window bounds are validated, throwing `DimensionMismatch`
when out of range, while routines do not scan matrices for singularity or poor conditioning.

## Java and mobile projects

From Java, call `KoblasEngine` methods through `Koblas.getDefault()` or an explicit engine such as
`KoblasEngine.getScalar()`. Pass every parameter from Java, including offsets, strides and leading dimensions:

```java
import com.eignex.koblas.Koblas;

double[] a = new double[] {2.0, 1.0, 1.0, 3.0};
double[] x = new double[] {3.0, 5.0};
double[] y = new double[2];
Koblas.getDefault().gemv(2, 2, 1.0, a, x, 0.0, y, false, 0, 2, 0, 1, 0, 1);
```

Android uses the same dependency as desktop JVM projects, with Java 17 bytecode support in your Android
Gradle Plugin and a minimum API level of 24. It uses the portable implementation; no NDK or native
library setup is needed.

For iOS, add the dependency to `commonMain` and declare the device and simulator targets:

```kotlin
kotlin {
    iosArm64()
    iosSimulatorArm64()
    sourceSets.commonMain.dependencies {
        implementation("com.eignex:koblas:<version>")
    }
}
```

Linking frameworks and running simulator tests require macOS with Xcode. No numerical library needs installing.
