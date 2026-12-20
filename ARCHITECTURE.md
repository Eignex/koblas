# Architecture

Koblas keeps its public surface in `com.eignex.koblas` and all execution details under `internal` in a single
multiplatform module. Platform source sets supply runtime selection, SIMD kernels and host-library bindings.

## Public surface

- `KoblasEngine` is a final class with an internal constructor owning dense Levels 1–3 BLAS routines over
  `DoubleArray` windows (`offset`, `stride`, column-major `lda`).
- `koblas` is a plain top-level field initialized from launch settings (see [engine selection](BACKENDS.md)).
- `KoblasEngine.scalar`, `simd`, `vendor`, `exactVendor` and `select` construct engines; `Vendor` names
  optional host libraries and `DimensionMismatch` reports invalid shapes or window bounds.

## Internal layout

| Package | Owns |
|---|---|
| `storage` | Window bounds, overlap checks, triangle geometry, region helpers and `BufferPool` for Level 3 packing. |
| `operations` | Alias staging, Level 2–3 preparation and whole-call host dispatch. |
| `scheduling` | Panel iteration, packing, product blocking, selected triangles and triangular traversal. |
| `kernels` | Independent vector, panel, packed-product and triangular kernel contracts grouped in `KernelSet`. |
| `kernels.scalar` | Portable scalar kernels over addressed windows. |
| `engine` | Startup selection, `VectorDispatch`, platform facts and measured tuning cutoffs. |
| `host` | Shared `HostBlas` contract and CBLAS ABI adaptation. |

## Execution model

Level 1 methods validate bounds, stage aliased windows and call `VectorDispatch` (or `ScalarVectorKernels` / `HostBlas`
directly on exact engines). Level 2 and 3 methods validate bounds, handle empty cases and `beta == 0.0` no-read
rules, stage overlapping operands, and then either hand an eligible whole call to `HostBlas` or run a shared
portable schedule over `KernelSet`.

Schedules allocate one-off panels to size and reuse scratch across product windows through a call-local
`BufferPool`. Alias snapshots live for the entire call and stay separate from reusable scratch.
Kernels own arithmetic and recommend grouping or packing geometry through their contract. Group width,
register tile, cache block and diagonal block are independent numbers, and scalar and SIMD backends
share the same schedules. `KernelSet` roles and scalar leaves have no dependency on `KoblasEngine`,
selection or operation preparation.

`KoblasEngine` holds a `KernelSet` (or `null` on an exact vendor engine), at most one `HostBlas` binding and
optional `EngineTuning`. Cutoffs live as direct predicates in `internal/engine/EngineTuning.kt`.

## Platforms and bytecode boundaries

JVM Vector API kernels live under `jvmJava25/internal/jvm25/simd` (matrix kernels initialize on first use;
vector dispatch binds at construction). JVM and Native host bindings live under `internal/jvm25/host` and
`internal/host`, with platform selection actuals in `internal/engine`. Tests mirror the owning internal package.

Project helpers carrying Vector API values or generic numeric callbacks must be source-inlined (or use primitive
callback interfaces), and `jvmJar` adds a local non-null fast path to Vector backend assertions.
`:koblas:verifyKernelBoundaries` enforces these representation rules and keeps `KoblasEngine` and `HostBlas`
out of `internal/scheduling`. See [JVM arithmetic boundaries](jvm-bytecode/README.md) for the verifier rules
and isolated allocation profiles.
