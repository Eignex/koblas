# JVM bytecode tools

The build uses two tools to keep allocation overhead out of SIMD kernels and benchmark timings.

- `VectorAssertions` rewrites Kotlin null checks in the published JAR’s SIMD kernels during
  `:koblas:jvmJar`. This avoids heap allocations when the JVM doesn’t inline a null check.
- `BenchmarkCallbacks` detects boxing in timed callbacks during benchmark checks and lab preparation.
  It only inspects the benchmark JAR.

Both tools use JDK 25’s Class-File API. Building them separately keeps the library compatible
with Java 17 and adds no runtime dependency.
