# JVM bytecode tools

The build-time tools use JDK 25's Class-File API. Baseline classes still target Java 17,
and the tools add no runtime dependency. Packaged tests exercise Java 17 and Java 25.

Production JVM compilations reject blanket null-assertion suppression flags. `jvmJar` gives expression and cast
null assertions inside `internal.jvm25.simd` an explicit local
non-null fast path. Null still reaches the original Kotlin failure helper. Both one- and two-argument
forms retain argument evaluation, failure messages, caller frames and casts. Parameter assertions
and all other namespaces remain byte-for-byte intact. The pass is idempotent. Every output class is verified
before replacing the JAR.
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

The benchmark module also runs `verifyBenchmarkCallbacks` before preparation and as part of
`check`. Timed `BenchmarkOperation` callbacks expose `invoke()D`. The verifier walks their
harness-side call paths, including nested helpers and virtual dispatch, and rejects erased
`FunctionN.invoke` calls, primitive box/unbox calls, and boxed method-reference adaptation.
It handles invokedynamic and class-based SAM implementations. Cold setup/reporting and the
measured library operation are outside this harness check. Captures record `primitive-double-v1`.
Compare numerical changes using the same callback representation.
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
