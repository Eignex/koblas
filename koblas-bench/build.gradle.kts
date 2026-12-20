@file:OptIn(org.jetbrains.kotlin.gradle.ExperimentalKotlinGradlePluginApi::class)

import java.io.File as JdkFile
import org.gradle.api.tasks.JavaExec

import org.gradle.jvm.toolchain.JavaLanguageVersion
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
        commonMain.dependencies {
            implementation(project(":koblas"))
            implementation("org.jetbrains.kotlinx:kotlinx-serialization-json")
        }
        jvmMain.dependencies {
            implementation(project(":koblas-bench:jmh"))
            implementation("com.eignex:lab-bench:$labBenchVersion")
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
                // Empty source sets (e.g. linuxMain on x64 + ARM64) have no klib to pass as a friend.
                val nativeFriends = libraries.filter { it.path.contains("koblas") && it.exists() }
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

val jvmCompilation = (kotlin.targets.getByName("jvm") as KotlinJvmTarget).compilations.getByName("main")
// CI checks both vendor bindings and verifies their single-thread evidence in the process log.
val smokeArguments = listOf("--case=gemm+32x21x48+uniform", "--warmups=0", "--samples=1", "--target-ms=1")

tasks.register<JavaExec>("jvmSelectedBenchmark") {
    group = "verification"
    classpath(jvmCompilation.output.allOutputs, configurations.getByName("jvmRuntimeClasspath"))
    mainClass.set("com.eignex.koblas.bench.JvmRunnerKt")
    javaLauncher.set(javaToolchains.launcherFor { languageVersion.set(JavaLanguageVersion.of(25)) })
    args(smokeArguments + listOf("--mode=jvm-vendor-openblas", "--forks=1"))
    jvmArgs("--enable-native-access=ALL-UNNAMED", "--sun-misc-unsafe-memory-access=deny")
}

tasks.register<Exec>("linuxX64SelectedBenchmark") {
    group = "verification"
    dependsOn("linkDebugExecutableLinuxX64")
    executable(layout.buildDirectory.file("bin/linuxX64/debugExecutable/koblas-bench.kexe").get().asFile)
    args(smokeArguments + "--mode=native-vendor-openblas")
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
