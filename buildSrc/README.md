# JVM bytecode tools

The build uses two tools to keep allocation overhead out of SIMD kernels and benchmark timings.

- `VectorAssertions` rewrites Kotlin null checks in the published JAR’s SIMD kernels during
  `:koblas:jvmJar`. This avoids heap allocations when the JVM doesn’t inline a null check.
- `BenchmarkCallbacks` detects boxing in timed callbacks during benchmark checks and lab preparation.
  It only inspects the benchmark JAR.

The `koblas.bytecode-tools` plugin compiles and runs the tools on JDK 25 even when Gradle runs
on an older JDK. Run their tests with `./gradlew :test` or as part of `./gradlew check`.
