package com.eignex.koblas.internal.engine

internal enum class EngineRuntime { Jvm, Native }
internal enum class OperatingSystem { Linux, MacOs, Windows, Other }
internal enum class Architecture { X86_64, Arm64, Other }
internal enum class CpuClass { X86_64, Avx2, Avx512, Arm64, Sve }

/** Process facts used by engine selection and internal tuning. */
internal data class HostPlatform(
    val operatingSystem: OperatingSystem,
    val architecture: Architecture,
    val cpuClass: CpuClass? = null,
)

internal expect fun hostPlatform(): HostPlatform

/** Reads the first value for [key] from `/proc/cpuinfo` on Linux, or null when unavailable. */
internal expect fun readLinuxCpuInfo(key: String): String?

internal fun cpuClass(architecture: Architecture, flags: String?): CpuClass? {
    if (flags.isNullOrBlank()) return null
    val features = flags.split(' ')
    return when (architecture) {
        Architecture.Arm64 -> when {
            "sve" in features -> CpuClass.Sve
            "asimd" in features || "neon" in features -> CpuClass.Arm64
            else -> null
        }
        Architecture.X86_64 -> when {
            "avx512f" in features -> CpuClass.Avx512
            "avx2" in features -> CpuClass.Avx2
            else -> CpuClass.X86_64
        }
        Architecture.Other -> null
    }
}

/**
 * Host facts from one platform's probes. Only Linux has a CPU information file to read, and Apple silicon
 * has Advanced SIMD without reporting it anywhere.
 */
internal fun detectHost(os: OperatingSystem, arch: Architecture, cpuInfo: (key: String) -> String?): HostPlatform {
    val flags = when {
        os == OperatingSystem.Linux -> cpuInfo(if (arch == Architecture.Arm64) "Features" else "flags")
        os == OperatingSystem.MacOs && arch == Architecture.Arm64 -> "asimd"
        else -> null
    }
    return HostPlatform(os, arch, cpuClass(arch, flags))
}
