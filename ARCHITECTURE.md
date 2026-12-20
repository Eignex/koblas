# Architecture

Koblas keeps the public BLAS engine, exact engine access and [Vendor] identifiers in
`com.eignex.koblas`, and execution details under `internal`. All of these belong to the same
multiplatform module; platform source sets supply their own runtime and arithmetic implementations.

## Public entry points

- `KoblasEngine` is a final class owning dense Levels 1–3 BLAS calls over `DoubleArray` windows with explicit
  extents, offsets, strides and column-major leading dimensions. Window bounds are validated before arithmetic
  runs. Level 1 methods stage aliased windows and call the engine's vector kernels; Level 2 and 3 methods
  prepare operands, handle overlapping buffers, dispatch eligible whole calls to a selected host library, and
  otherwise invoke shared schedules.
- Applications may assign `koblas` during startup; launch settings initialize its first value. Callers own
  startup order and safe publication. Reads and writes have no lazy delegate or synchronization.
- `KoblasEngine.scalar`, `KoblasEngine.simd`, `KoblasEngine.vendor`, `KoblasEngine.exactVendor` and
  `KoblasEngine.select` expose built-in engines; `Vendor` identifies optional host libraries.

## Internal ownership

| Package | Owns |
|---|---|
| `storage` | Window bounds, dense overlap, triangle geometry, region helpers and internal `BufferPool` for Level 3 packing. |
| `operations` | Alias staging, Level 2–3 preparation and host whole-call dispatch. |
| `scheduling` | Panel iteration, packing, product blocking, selected triangles and triangular traversal. |
| `kernels` | Independent vector, panel, packed-product and triangular kernel contracts grouped in `KernelSet`. |
| `kernels.scalar` | Portable scalar vector, panel, product and triangular kernels over addressed windows. |
| `engine` | Startup selection, `VectorDispatch`, fixed kernel roles, one optional host library, host facts and measured cutoffs. |
| `host` | Shared `HostBlas` contract and CBLAS ABI adaptation. |

Matrix methods prepare their operands and either hand an eligible whole call to the engine's selected
`HostBlas` binding or call a shared schedule over the engine's `KernelSet`. Preparation settles shapes, empty
cases, BLAS no-read rules and aliasing before arithmetic writes the destination.

Schedules own traversal and block-sized buffer extents. Kernels own arithmetic and recommend grouping or packing
geometry through their contract. The schedule can process a smaller group; group width, register tile,
cache block and diagonal block are independent quantities. Scalar and SIMD engines share the schedules.

`KernelSet` groups independent `VectorKernels`, `PanelKernels`, `PackedProductKernels` and `TriangularKernels`
implementations with no dependency on `KoblasEngine`, engine selection or operation preparation. Scalar leaves
depend only on storage and kernel contracts; they do not invoke operation preparation or shared schedules.

Vector API values, masks and shuffles stay inside a concrete backend entry: project helpers
that carry them are Kotlin `inline` functions. Ordinary primitive/array kernel boundaries may
remain outlined. Blanket scalar inlining grows callers and can move compilation cliffs rather
than remove them.

Higher-order arithmetic helpers are source-inlined, or accept primitive callback interfaces.
The packaged boundary check rejects generic `FunctionN` arguments entering kernels, schedules
or operation preparation. Startup factories, buffer factories used only on pool misses and
compiler-generated public facade bridges may remain outlined.

Vector backend expression and cast null assertions have a local non-null fast path in the
packaged artifact. Only null reaches the original Kotlin failure helper; argument evaluation,
exception behavior and casts remain intact. Scalar code and parameter checks are unchanged.
`verifyKernelBoundaries`, part of `check`, rejects typed project calls carrying Vector values
and unguarded Vector backend assertions, including method-handle and lambda-bootstrap references.
It reads baseline and Java 25 bytecode independently of Kotlin metadata. These checks enforce
representation boundaries; throughput and allocation checks still validate compiled kernels.

## Platforms

JVM Vector API kernels remain under `jvmJava25/internal/jvm25/simd`. JVM and native host bindings remain
under `internal/jvm25/host` and `internal/host`. Platform selection uses `internal/engine` actuals.
Consumers own matrix and vector containers; platform implementation and build setup stay within Koblas.

Tests mirror the internal package that owns the implementation. Public API and published-artifact
checks exercise calls through `KoblasEngine`.

`KoblasEngine` holds a `KernelSet` (or `null` for an exact vendor engine), at most one `HostBlas`
binding and optional `EngineTuning`. The default owned engine binds no host library; `auto` stops at the first
available compatible vendor. Missing exports and calls below its cutoffs use the owned `KernelSet`. Runtime
dispatch and internal attribution share provider lookup.

The JVM initializes SIMD matrix kernel providers on first use. Vector dispatch binds its providers at engine
construction through `VectorDispatch`.

Tuning cutoffs live in `internal/engine/EngineTuning.kt` as direct predicates; unmeasured targets borrow
compatible estimates. The benchmark fitter reports cutoffs for one backend and retains target provenance
for review before those predicates are updated.

`koblas-bench` owns CPU model and active SVE-width probes and formats thread evidence for reports.
The library detects only the host facts used by engine selection and tuning.
