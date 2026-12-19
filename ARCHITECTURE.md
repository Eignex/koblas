# Architecture

Koblas keeps the public BLAS engine contract, exact engine access and vendor metadata in
`com.eignex.koblas`, and execution details under `internal`. All of these belong to the same
multiplatform module; platform source sets supply their own runtime and arithmetic implementations.

## Public entry points

- `KoblasEngine` owns dense Levels 1–3 BLAS calls over `DoubleArray` windows with explicit extents, offsets,
  strides and column-major leading dimensions. Window bounds are validated before arithmetic runs. Its matrix
  methods prepare their operands, handle overlapping buffers and invoke shared schedules.
- Applications may assign `koblas` during startup; launch settings initialize its first value. Callers own
  startup order and safe publication. Reads and writes have no lazy delegate or synchronization.
- `KoblasEngine.scalar`, `KoblasEngine.simd` and `KoblasEngine.exactVendor` expose exact engines;
  `Vendor`, `EngineImplementation` and `ThreadEvidence` describe their capabilities and provenance.

## Internal ownership

| Package | Owns |
|---|---|
| `storage` | Shared window bounds and internal `BufferPool` for Level 3 packing. |
| `storage.dense` | Dense window overlap, triangle geometry and region helpers. |
| `operations` | BLAS window validation, alias staging, Level 1–3 preparation and host dispatch. |
| `scheduling` | Representation-independent panel iteration. |
| `scheduling.dense` | Panels, packing, product blocking, selected triangles and triangular traversal. |
| `kernels` | Independent `EngineKernels` arithmetic and geometry, plus the `KernelProvider` contract. |
| `kernels.scalar` | The complete scalar engine and numerical leaves over addressed windows. |
| `engine` | Startup selection, fixed kernel roles, one optional host library, host facts and measured cutoffs. |
| `host` | Shared host-library contracts and ABI adaptation. |

A default matrix method prepares its operands and calls a shared schedule, which invokes the selected
kernel provider. Preparation settles shapes, empty cases, BLAS no-read rules and aliasing before
arithmetic writes the destination. The built-in engine can hand an eligible whole call to its selected host library;
that binding owns its argument preparation and numerical library call.

Schedules own traversal and block-sized buffer extents. Kernels own arithmetic and recommend grouping or packing
geometry through their contract. The schedule can process a smaller group; group width, register tile,
cache block and diagonal block are independent quantities. Scalar and SIMD engines share the schedules.

`EngineKernels` has no public BLAS operations or dependency on engine selection and preparation.
`KernelProvider` combines the arithmetic role contracts; backends implement `KernelProvider` and `HostBlas`
independently of `KoblasEngine`. Backend geometry and body attribution stay with the numerical callbacks they
describe. Scalar leaves depend on storage and kernel contracts. They do not invoke operation preparation
or shared schedules.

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

`BuiltinEngine` binds fixed vector, panel, product and triangular kernel roles, plus at most one
host library. The default owned engine binds none; `auto` stops at the first available compatible vendor. Missing exports and calls
below its cutoffs use the owned kernels. Internal factories keep kernel types through selection; tuning
binds the selected vendor once. Runtime dispatch and attribution share provider lookup.

The JVM initializes SIMD matrix kernel providers on first use or provider inspection. Vector dispatch
binds its own providers at engine construction.

Tuning cutoffs live in `internal/engine/EngineTuning.kt` as direct predicates; unmeasured targets borrow
compatible estimates. The benchmark fitter reports cutoffs for one backend and retains target provenance
for review before those predicates are updated.

`koblas-bench` owns CPU model and active SVE-width probes and formats thread evidence for reports.
The library detects only the host facts used by engine selection and tuning.
