package com.eignex.koblas.internal.engine

import java.io.File

private val host: HostPlatform by lazy { detectHost(operatingSystem(), architecture(), ::readLinuxCpuInfo) }

internal actual fun hostPlatform(): HostPlatform = host

private fun operatingSystem(): OperatingSystem {
    if (System.getProperty("java.vm.name") == "Dalvik") return OperatingSystem.Other
    val name = System.getProperty("os.name").orEmpty()
    return when {
        name.startsWith("Linux", ignoreCase = true) -> OperatingSystem.Linux
        name.startsWith("Mac", ignoreCase = true) -> OperatingSystem.MacOs
        name.startsWith("Windows", ignoreCase = true) -> OperatingSystem.Windows
        else -> OperatingSystem.Other
    }
}

private fun architecture(): Architecture = when (System.getProperty("os.arch")) {
    "amd64", "x86_64", "x64" -> Architecture.X86_64
    "aarch64", "arm64" -> Architecture.Arm64
    else -> Architecture.Other
}

internal actual fun readLinuxCpuInfo(key: String): String? {
    try {
        File("/proc/cpuinfo").bufferedReader().use { reader ->
            while (true) {
                val line = reader.readLine() ?: return null
                if (line.startsWith(key)) return line.substringAfter(':').trim().ifEmpty { null }
            }
        }
    } catch (_: java.io.IOException) {
        return null
    }
}
