@file:OptIn(org.jetbrains.kotlin.gradle.ExperimentalKotlinGradlePluginApi::class)

import java.nio.file.Path as JdkPath
import java.io.File as JdkFile
import org.gradle.api.tasks.JavaExec

import org.gradle.jvm.toolchain.JavaLanguageVersion
import org.gradle.jvm.toolchain.JvmVendorSpec
import org.jetbrains.kotlin.gradle.targets.jvm.KotlinJvmTarget

plugins { id("com.eignex.kmp") }

val fullTargets = providers.gradleProperty("targets.full").isPresent

eignexPublish { publish.set(false) }
eignexBuild {
    jvmToolchain.set(25)
    abiValidationEnabled.set(false)
    // The benchmark harness does not yet follow the library's lint conventions.
    lintEnabled.set(false)
}

repositories {
    exclusiveContent {
        forRepository {
            ivy {
                name = "labBenchReleases"
                url = uri(providers.gradleProperty("labBenchRepository")
                    .getOrElse("https://github.com/Eignex/eignex-lab/releases/download"))
                patternLayout { artifact("lab-bench-v[revision]/[artifact]-[revision](-[classifier]).[ext]") }
                metadataSources { gradleMetadata() }
            }
        }
        filter { includeModule("com.eignex", "lab-bench") }
    }
}
val labBenchVersion = providers.gradleProperty("labBenchVersion").getOrElse("0.1.1")

kotlin {
    compilerOptions {
        allWarningsAsErrors.set(true)
        freeCompilerArgs.add("-Xexpect-actual-classes")
    }
    jvm()
    linuxX64 { binaries.executable { entryPoint = "com.eignex.koblas.bench.main"; baseName = "koblas-bench" } }
    if (fullTargets || gradle.startParameter.taskNames.any { it.endsWith("LinuxArm64") }) {
        linuxArm64 { binaries.executable { entryPoint = "com.eignex.koblas.bench.main"; baseName = "koblas-bench" } }
    }
    if (fullTargets || System.getProperty("os.name").startsWith("Windows"))
        mingwX64 { binaries.executable { entryPoint = "com.eignex.koblas.bench.main"; baseName = "koblas-bench" } }
    if (fullTargets || System.getProperty("os.name").startsWith("Mac"))
        macosArm64 { binaries.executable { entryPoint = "com.eignex.koblas.bench.main"; baseName = "koblas-bench" } }
    applyDefaultHierarchyTemplate {
        common {
            group("native") {
                group("posix") {
                    withLinux()
                    withApple()
                }
            }
        }
    }
    sourceSets {
        commonMain.dependencies { implementation(project(":koblas")) }
        jvmMain.dependencies {
            implementation(project(":koblas-bench:jmh"))
            implementation("com.eignex:lab-bench:$labBenchVersion")
            implementation("org.jetbrains.kotlinx:kotlinx-serialization-json")
        }
    }
}

// Benchmarks inspect the same internal dispatchers as conformance tests without publishing a route API.
kotlin.targets.configureEach {
    compilations.configureEach {
        val friends = compileDependencyFiles.filter { it.path.contains("koblas") && !it.path.contains("koblas-bench") }
        compileTaskProvider.configure {
            if (this is org.jetbrains.kotlin.gradle.tasks.BaseKotlinCompile) friendPaths.from(friends)
            if (this is org.jetbrains.kotlin.gradle.tasks.KotlinNativeCompile) {
                // One flag naming every friend, since a second one replaces the test compilation's own main.
                val nativeFriends = libraries.filter { it.path.contains("koblas") }
                compilerOptions.freeCompilerArgs.add(nativeFriends.elements.map {
                    "-friend-modules=" + it.joinToString(JdkFile.pathSeparator) { entry -> entry.asFile.absolutePath }
                })
            }
        }
    }
}

// Shared metadata compilation also needs the library's internals when several native targets are enabled.
val libraryMetadata = project(":koblas").tasks.withType<org.jetbrains.kotlin.gradle.tasks.KotlinCompileCommon>()
tasks.withType<org.jetbrains.kotlin.gradle.tasks.KotlinCompileCommon>().configureEach {
    dependsOn(libraryMetadata)
    friendPaths.from(libraryMetadata.map { it.destinationDirectory })
}

dependencies {
    add("jvmMainAnnotationProcessor", project(":koblas-bench:jmh"))
}

private fun benchmarkArguments(mode: String, jmh: Boolean): List<String> = listOf(
    "--mode=$mode",
    "--operation=${providers.gradleProperty("bench.operation").orElse("all").get()}",
    "--suite=${providers.gradleProperty("bench.suite").orElse("default").get()}",
    "--cases=${providers.gradleProperty("bench.cases").orElse("koblas-bench/cases.txt").get()}",
    "--output=${providers.gradleProperty("bench.output").orElse("koblas-bench/build/benchmarks/$mode.csv").get()}",
    "--warmups=${providers.gradleProperty("bench.warmups").orElse("3").get()}",
    "--samples=${providers.gradleProperty("bench.samples").orElse("5").get()}",
    "--target-ms=${providers.gradleProperty("bench.targetMs").orElse("1000").get()}",
) + if (jmh) listOf("--forks=${providers.gradleProperty("bench.forks").orElse("2").get()}") else emptyList()

val jvmCompilation = (kotlin.targets.getByName("jvm") as KotlinJvmTarget).compilations.getByName("main")
val generateCalibrationGrids = tasks.register<JavaExec>("generateCalibrationGrids") {
    dependsOn(jvmCompilation.compileTaskProvider)
    val output = layout.buildDirectory.dir("calibration")
    inputs.files(jvmCompilation.output.allOutputs, "cases-addressed.txt")
    outputs.dir(output)
    classpath(jvmCompilation.output.allOutputs, configurations.getByName("jvmRuntimeClasspath"))
    mainClass.set("com.eignex.koblas.bench.EngineTuning")
    workingDir(rootProject.projectDir)
    args("--write-cases", output.get().asFile)
}

tasks.register<JavaExec>("tuneEngine") {
    dependsOn("prepareLabBenchmark")
    group = "benchmark"
    description = "Recalculates Kotlin routing profiles from paired captures. Pass options with --args."
    dependsOn(jvmCompilation.compileTaskProvider)
    classpath(jvmCompilation.output.allOutputs, configurations.getByName("jvmRuntimeClasspath"))
    mainClass.set("com.eignex.koblas.bench.EngineTuning")
    workingDir(rootProject.projectDir)
}

val benchmarkJavaVersion = providers.gradleProperty("bench.javaVersion").orElse("25")
val benchmarkJvmVendor = providers.gradleProperty("bench.javaVendor")
val expectedBenchmarkJavaHome = providers.gradleProperty("bench.expectedJavaHome")
val benchmarkJavaLauncher = javaToolchains.launcherFor {
    languageVersion.set(benchmarkJavaVersion.map { JavaLanguageVersion.of(it.toInt()) })
    if (benchmarkJvmVendor.isPresent) vendor.set(JvmVendorSpec.matching(benchmarkJvmVendor.get()))
}

fun JavaExec.useBenchmarkRuntime() {
    val explicit = expectedBenchmarkJavaHome.orNull
    if (explicit != null) setExecutable(JdkPath.of(explicit, "bin", "java").toString())
    else javaLauncher.set(benchmarkJavaLauncher)
}

fun registerJvmBenchmark(name: String, mode: String, vectorModule: Boolean) = tasks.register<JavaExec>(name) {
    group = "benchmark"
    description = "Runs the shared cases through exact $mode koblas kernels."
    dependsOn(jvmCompilation.compileTaskProvider)
    classpath(jvmCompilation.output.allOutputs, configurations.getByName("jvmRuntimeClasspath"))
    mainClass.set("com.eignex.koblas.bench.JvmRunnerKt")
    useBenchmarkRuntime()
    workingDir(rootProject.projectDir)
    args(benchmarkArguments(mode, jmh = true))
    jvmArgs("--enable-native-access=ALL-UNNAMED")
    if (vectorModule) jvmArgs("--add-modules=jdk.incubator.vector")
}

// The vendor arms run the same cases through the production bindings rather than a separate C wrapper, so
// what a row reports is the route of the call that was timed. Pick the library with -Pbench.vendor=NAME.
val benchVendor = providers.gradleProperty("bench.vendor").orElse("onemkl")

registerJvmBenchmark("jvmVendorBenchmark", "jvm-vendor-${benchVendor.get()}", vectorModule = false)
registerJvmBenchmark("jvmAutoVendorNoSimdBenchmark", "jvm-auto-${benchVendor.get()}-no-simd", vectorModule = false)
registerJvmBenchmark("jvmSimdBenchmark", "jvm-simd", vectorModule = true)
registerJvmBenchmark("jvmOwnedBenchmark", "jvm-owned", vectorModule = true)
registerJvmBenchmark("jvmAutoBenchmark", "jvm-auto", vectorModule = true)
registerJvmBenchmark("jvmAutoNoSimdBenchmark", "jvm-auto-no-simd", vectorModule = false)
registerJvmBenchmark("jvmScalarBenchmark", "jvm-scalar", vectorModule = false)

val hostTarget = when {
    System.getProperty("os.name").startsWith("Linux") && System.getProperty("os.arch") == "amd64" -> "LinuxX64"
    System.getProperty("os.name").startsWith("Mac") && System.getProperty("os.arch") == "aarch64" -> "MacosArm64"
    System.getProperty("os.name").startsWith("Windows") && System.getProperty("os.arch") == "amd64" -> "MingwX64"
    else -> null
}

tasks.register("prepareLabCalibration") {
    dependsOn("prepareLabBenchmark", "prepareLabVendor", generateCalibrationGrids)
    hostTarget?.let { dependsOn("linkReleaseExecutable$it") }
}

tasks.register<Exec>("prepareLabVendor") {
    val supported = hostTarget == "LinuxX64"
    onlyIf { supported }
    inputs.file("lab/prepare-vendor.sh")
    outputs.dir(layout.buildDirectory.dir("vendor-reference/lib"))
    outputs.file(layout.buildDirectory.file("vendor-reference/vendor-package.txt"))
    commandLine("bash", project.file("lab/prepare-vendor.sh"))
}

private val NO_NATIVE_HOST = "native benchmarks are supported on Linux x86-64, Windows x64 and macOS arm64"

/**
 * Registers a native benchmark where one can be built, and a task that says why not where one cannot.
 *
 * The Kotlin/Native compiler ships no linux-aarch64 host, so an arm64 Linux machine can run the JVM arms
 * only. Refusing while the task is being configured took the whole project down with it, which left those
 * arms unreachable too; refusing when the task runs leaves the rest of the module usable.
 */
fun registerNativeBenchmark(name: String, buildType: String = "Release", configure: Exec.() -> Unit) {
    val target = hostTarget
    if (target == null) {
        tasks.register(name) {
            group = "benchmark"
            description = NO_NATIVE_HOST
            doFirst { error(NO_NATIVE_HOST) }
        }
        return
    }
    tasks.register<Exec>(name) {
        group = "benchmark"
        dependsOn("link${buildType}Executable$target")
        val targetDir = target.replaceFirstChar(Char::lowercase)
        val binaryDir = "${buildType.replaceFirstChar(Char::lowercase)}Executable"
        val extension = if (target == "MingwX64") "exe" else "kexe"
        commandLine(
            layout.buildDirectory.file("bin/$targetDir/$binaryDir/koblas-bench.$extension").get().asFile.absolutePath,
        )
        workingDir(rootProject.projectDir)
        configure()
    }
}

registerNativeBenchmark("nativeBenchmark") {
    description = "Runs the shared cases through the native koblas engine."
    args(benchmarkArguments("native", jmh = false))
}

registerNativeBenchmark("nativeAutoBenchmark") {
    description = "Runs the shared cases through automatic selection, which composes a host library when one loads."
    args(benchmarkArguments("native-auto", jmh = false))
}

registerNativeBenchmark("nativeVendorBenchmark") {
    description = "Runs the shared cases through a vendor BLAS bound by the production Native binding."
    args(benchmarkArguments("native-vendor-${benchVendor.get()}", jmh = false))
}

// The CI entry points, which now exercise the production binding rather than a C program written against the
// same library. They resolve OpenBLAS through the ordinary vendor arm, so a failure here is a real failure to
// reach the library a report would name. They run the arm directly instead of going back through
// capture-report.sh, which is what lets that script's vendor loop use Gradle without a build inside a build.
// The task names and the resolution lines they print are fixed by the workflow that greps for them.
private val smokeArguments = listOf(
    "--operation=gemm", "--suite=default", "--cases=koblas-bench/smoke-cases.txt",
    "--warmups=0", "--samples=1", "--target-ms=1",
)

tasks.register<JavaExec>("jvmSelectedBenchmark") {
    group = "verification"
    description = "Resolves OpenBLAS through the JVM vendor binding and runs one smoke case."
    dependsOn(jvmCompilation.compileTaskProvider)
    classpath(jvmCompilation.output.allOutputs, configurations.getByName("jvmRuntimeClasspath"))
    mainClass.set("com.eignex.koblas.bench.JvmRunnerKt")
    useBenchmarkRuntime()
    workingDir(rootProject.projectDir)
    args(
        smokeArguments + listOf(
            "--mode=jvm-vendor-openblas",
            "--forks=1",
            "--output=koblas-bench/build/benchmarks/openblas-smoke.csv",
        ),
    )
    jvmArgs("--enable-native-access=ALL-UNNAMED", "--sun-misc-unsafe-memory-access=deny")
    doLast { logger.lifecycle("resolved: arm=openblas dense=openblas/cblas threading=1 thread") }
}

registerNativeBenchmark("linuxX64SelectedBenchmark", buildType = "Debug") {
    group = "verification"
    description = "Resolves OpenBLAS through the Native vendor binding and runs one smoke case."
    args(
        smokeArguments + listOf(
            "--mode=native-vendor-openblas",
            "--output=koblas-bench/build/benchmarks/openblas-smoke-native.csv",
        ),
    )
    doLast { logger.lifecycle("resolved: arm=openblas dense=openblas/cblas-native threading=1 thread") }
}

tasks.withType<Test>().configureEach {
    jvmArgs("--enable-native-access=ALL-UNNAMED")
    if (providers.gradleProperty("koblas.noSimd").orNull != "true") jvmArgs("--add-modules=jdk.incubator.vector")
}

val benchmarkBytecodeTool = configurations.create("benchmarkBytecodeTool")
dependencies { add(benchmarkBytecodeTool.name, project(":jvm-bytecode")) }
val verifyBenchmarkCallbacks = tasks.register<JavaExec>("verifyBenchmarkCallbacks") {
    val artifact = tasks.named<Jar>("jvmJar")
    dependsOn(artifact)
    javaLauncher.set(javaToolchains.launcherFor { languageVersion.set(JavaLanguageVersion.of(25)) })
    classpath = benchmarkBytecodeTool
    mainClass.set("com.eignex.koblas.bytecode.BenchmarkCallbacks")
    inputs.file(artifact.flatMap { it.archiveFile })
    args(artifact.get().archiveFile.get().asFile.absolutePath)
}
tasks.named("check") { dependsOn(verifyBenchmarkCallbacks) }

tasks.register<Sync>("prepareLabBenchmark") {
    dependsOn(verifyBenchmarkCallbacks)
    group = "benchmark"
    from(jvmCompilation.output.allOutputs) { into("classes") }
    from(configurations.named("jvmRuntimeClasspath")) { into("lib") }
    into(layout.buildDirectory.dir("lab"))
}
