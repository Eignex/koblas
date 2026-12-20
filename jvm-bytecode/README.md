# JVM arithmetic boundaries

`./gradlew check` runs `:koblas:verifyKernelBoundaries` against the packaged JVM artifact.
Project calls carrying Vector API values, masks or shuffles must be source-inlined. The verifier
checks typed direct invocations, method handles and lambda bootstrap references without relying
on Kotlin metadata. Primitive/array kernels may remain outlined. The tool is a build dependency
and is not shipped with the library.

Production JVM compilations reject blanket null-assertion suppression flags. `jvmJar` gives expression and cast
null assertions inside `internal.jvm25.simd` an explicit local
non-null fast path. Null still reaches the original Kotlin failure helper. Both one- and two-argument
forms retain argument evaluation, failure messages, caller frames and casts. Parameter assertions
and all other namespaces remain byte-for-byte intact. The pass is idempotent; the boundary verifier
rejects unguarded backend assertions. Every output class is verified before replacing the JAR.
The tool classpath and JDK runtime version participate in Gradle cache inputs.

`check` also runs the isolated dense SIMD allocation profiles in ordinary, no-FMA and narrow/no-FMA
JVMs, unless SIMD is withheld with `koblas.noSimd`. They cover raw panels and whole operations with
retained scratch. These JVMs run without coverage instrumentation because instrumentation itself can
prevent Vector carrier elimination.

The two focused `simdVectorBoundaryAllocationCheck` profiles additionally forbid HotSpot from
inlining `Intrinsics.checkNotNull`: absolute sum and both maximum-index paths must remain
allocation-free at lengths 17, 129, 4097 and 65537. These probes exercise an opaque-call boundary
without depending on a particular caller's JIT budget. Runtime alignment and vendor checks remain
part of the full target gate.

At arithmetic seams in `internal.kernels`, `internal.scheduling` and `internal.operations`,
the same verifier rejects surviving project calls that accept generic `FunctionN` arguments.
Source-inline these higher-order helpers or use a primitive callback interface when work must
be retained. Startup and allocation-on-miss factories, and compiler-generated default-argument bridges,
remain ordinary calls. This rule does not require inlining ordinary primitive/array helpers.

Dense schedules receive a `KernelSet` and operand windows as arrays, offsets, strides and extents after
validation and alias staging. The packaged verifier rejects `KoblasEngine` and `HostBlas` fields,
arguments and results at scheduling declarations and calls, including helper results, method handles and
dynamic call sites/constants. This keeps engine selection and host dispatch outside numerical scheduling.
These rules check visible bytecode types rather than proving the absence of arbitrary allocation through
erased objects or reflection; the isolated allocation probes independently check the measured paths.
Primitive helpers and backend dispatch may remain outlined.

Source inlining removes a typed helper call before C1 or C2 compiles the caller. It does not
guarantee that a larger caller compiles faster or that dispatch inlines. The checker cannot infer
Vector values hidden by erased `Object` signatures. Allocation profiles remain necessary, and
C1 alone does not supply C2's Vector API intrinsics.

The build-time tools use JDK 25's Class-File API. Baseline classes still target Java 17,
and the tools add no runtime dependency. Packaged tests exercise Java 17 and Java 25.

Keep ordinary array and parameter checks. They supply nullness facts to the JIT, and removing
them changes compilation and inlining decisions. Neither blanket assertion removal nor blanket
scalar inlining is an enforceable performance policy.

The more general rules are:

- Keep normal tiering as the primary deployment comparison. C1 profiles can help C2 optimize;
  forcing C2 alone changes more than the compiler that eventually runs a hot method.
- Keep outlined numerical kernels on primitive and array signatures. A large primitive-only
  method does not have to inline into its caller to avoid vector allocation.
- Source-inline small helpers that carry Vector API values across a call boundary.
- Source-inline generic numeric callbacks, or use a primitive signature when the callback
  must remain outlined. Generic callbacks can box a `Double` even under C2.
- Inspect the measured fork's compilation log and attribute allocation to its stack before
  changing kernels. Expected scratch allocation and benchmark boxing are separate costs.

The benchmark module also runs `verifyBenchmarkCallbacks` before preparation and as part of
`check`. Timed `BenchmarkOperation` callbacks expose `invoke()D`. The verifier walks their
harness-side call paths, including nested helpers and virtual dispatch, and rejects erased
`FunctionN.invoke` calls, primitive box/unbox calls, and boxed method-reference adaptation.
It handles invokedynamic and class-based SAM implementations. Cold setup/reporting and the
measured library operation are outside this harness check. Captures and regression controls
record `primitive-double-v1`; compare numerical changes using the same callback representation.
Inherited callback and helper bodies are resolved through their superclass and interface declarations,
including an implementation inherited from a superclass that does not itself implement the callback interface.
Nested lambda targets are followed from timed code, including callbacks constructed during setup and
later invoked through JDK interfaces. Class-based implementations of those interfaces are checked too.
Dispatch conservatively includes every packaged implementation of a reachable interface signature;
it does not infer which callback instance a field or parameter holds. Opaque `MethodHandle.invoke`,
`invokeExact` and `invokeWithArguments` calls are rejected on timed harness paths because their
runtime targets cannot be inspected. External numerical-library bytecode remains outside this check.
Lambda argument and result adaptation and
explicit wrapper constructors count as boxing, while widening between primitive results remains allowed.

Backend implementations are separate from `KoblasEngine`. `KoblasEngine` and operation preparation validate
and stage operands before passing primitive windows to `KernelSet` roles (`VectorKernels`, `PanelKernels`,
`PackedProductKernels`, `TriangularKernels`) or `HostBlas`. JVM foreign-memory transfers and Native pinning
accept the same primitive geometry.
