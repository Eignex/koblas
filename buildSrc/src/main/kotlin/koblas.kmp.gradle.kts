@file:OptIn(org.jetbrains.kotlin.gradle.ExperimentalKotlinGradlePluginApi::class)

plugins {
    id("com.eignex.kmp")
}

repositories {
    maven("https://central.sonatype.com/repository/maven-snapshots/") {
        mavenContent { snapshotsOnly() }
        content { includeGroup("com.eignex") }
    }
    ivy {
        url = uri("https://github.com/Eignex/kbuild/releases/download")
        patternLayout { artifact("v[revision]/[artifact]-[revision](-[classifier]).[ext]") }
        metadataSources { gradleMetadata() }
        content { includeModule("com.eignex", "kbuild-platform") }
    }
}

val fullTargets = providers.gradleProperty("targets.full").isPresent
val osName = System.getProperty("os.name").orEmpty()

eignexBuild {
    jvmToolchain.set(25)
}

kotlin {
    compilerOptions {
        allWarningsAsErrors.set(true)
        freeCompilerArgs.add("-Xexpect-actual-classes")
    }
    jvm()
    linuxX64()
    if (fullTargets || gradle.startParameter.taskNames.any { it.endsWith("LinuxArm64") }) linuxArm64()
    if (fullTargets || osName.startsWith("Windows")) mingwX64()
    if (fullTargets || osName.startsWith("Mac")) macosArm64()
}
