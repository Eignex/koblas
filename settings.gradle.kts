rootProject.name = "koblas"

plugins {
    // Auto-provisions the required JDK.
    id("org.gradle.toolchains.foojay-resolver-convention") version "1.0.0"
}

include(
    ":koblas",
    ":koblas-bench",
    ":koblas-bench:jmh",
)
