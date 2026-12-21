@file:OptIn(org.jetbrains.kotlin.gradle.ExperimentalKotlinGradlePluginApi::class)

import java.io.File as JdkFile
import org.gradle.api.artifacts.component.ProjectComponentIdentifier
import org.gradle.api.tasks.JavaExec
import org.gradle.jvm.toolchain.JavaLanguageVersion
import org.jetbrains.kotlin.gradle.plugin.mpp.KotlinNativeTarget
import org.jetbrains.kotlin.gradle.targets.jvm.KotlinJvmTarget

plugins { id("koblas.kmp") }

eignexPublish { publish.set(false) }
eignexBuild {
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
    targets.withType<KotlinNativeTarget>().configureEach {
        binaries.executable {
            entryPoint = "com.eignex.koblas.bench.main"
            baseName = "koblas-bench"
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
val friendMetadataAttribute = Attribute.of("com.eignex.koblas.friendMetadata", Boolean::class.javaObjectType)
val koblasFriendMetadata = configurations.create("koblasFriendMetadata") {
    isCanBeConsumed = false
    isCanBeResolved = true
    attributes.attribute(friendMetadataAttribute, true)
}
dependencies {
    add(koblasFriendMetadata.name, project(":koblas"))
}
kotlin.targets.configureEach {
    val isMetadata = name == "metadata"
    compilations.configureEach {
        val koblasFriends = if (isMetadata) {
            koblasFriendMetadata
        } else {
            configurations.named(compileDependencyConfigurationName).map { config ->
                config.incoming.artifactView {
                    componentFilter { it is ProjectComponentIdentifier && it.projectPath == ":koblas" }
                }.files
            }
        }
        val associatedOutputs = files(associatedCompilations.map { it.output.allOutputs })
        compileTaskProvider.configure {
            if (this is org.jetbrains.kotlin.gradle.tasks.BaseKotlinCompile) {
                friendPaths.from(koblasFriends)
            }
            if (this is org.jetbrains.kotlin.gradle.tasks.KotlinNativeCompile) {
                // One flag naming every friend, since a second one replaces the test compilation's own main.
                // Empty source sets (e.g. linuxMain on x64 + ARM64) have no klib to pass as a friend.
                val nativeFriends = files(koblasFriends, associatedOutputs)
                val compileLibraries = libraries
                compilerOptions.freeCompilerArgs.addAll(
                    nativeFriends.elements.zip(compileLibraries.elements) { friendEntries, libraryEntries ->
                        val friendRoots = friendEntries.map { it.asFile.toPath() }
                        val existing = libraryEntries.map { it.asFile }.filter { lib ->
                            lib.exists() && friendRoots.any { root -> lib.toPath().startsWith(root) }
                        }
                        if (existing.isEmpty()) emptyList()
                        else listOf("-friend-modules=" + existing.joinToString(JdkFile.pathSeparator) { it.absolutePath })
                    },
                )
            }
        }
    }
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

tasks.register<Sync>("prepareLabBenchmark") {
    group = "benchmark"
    from(jvmCompilation.output.allOutputs) { into("classes") }
    from(configurations.named("jvmRuntimeClasspath")) { into("lib") }
    into(layout.buildDirectory.dir("lab"))
}
