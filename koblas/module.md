# Module koblas

Double-precision dense BLAS Levels 1–3 for Kotlin Multiplatform over column-major `DoubleArray` windows.

Operations run through the shared engine [koblas][com.eignex.koblas.koblas], initialized from the
`koblas.engine` JVM property, `KOBLAS_ENGINE` environment variable or the default owned engine.
Applications may assign it during ordered startup,
before library operations or concurrent work. Callers own safe publication; configuration and reads are
unsynchronized. [KoblasEngine][com.eignex.koblas.KoblasEngine] names
exact engines, such as portable Kotlin through [KoblasEngine.scalar][com.eignex.koblas.KoblasEngine.scalar].
Engines share validation, alias handling and scheduling, and differ only in arithmetic: rounding, FMA,
exceptional results and tied-index choices follow the selected implementation.

Matrix containers, factorizations and solvers are outside this library. Concurrent calls need separate
mutable destinations.

# Package com.eignex.koblas

The default [koblas] engine, the [KoblasEngine] Levels 1–3 BLAS contract, exact built-in engines for
comparisons, and vendor metadata ([Vendor], [EngineImplementation], [ThreadEvidence]).

Dense matrices are column-major: entry `A(i, j)` sits at `offset + i + j * lda`. Vectors address entry `i`
at `offset + i * stride` with positive or negative strides. Every routine validates its window bounds and
throws [DimensionMismatch] before writing when an extent, offset or leading dimension is out of bounds.
