package com.eignex.koblas.bench

import com.eignex.koblas.internal.engine.OperatingSystem
import com.eignex.koblas.internal.engine.hostPlatform
import com.eignex.koblas.internal.engine.readLinuxCpuInfo

/** CPU model reported by Linux, or null when the platform supplies no model. */
internal fun cpuModel(): String? =
    if (hostPlatform().operatingSystem == OperatingSystem.Linux) readLinuxCpuInfo("model name") else null

/** Active SVE width for benchmark provenance, without changing the vector configuration. */
internal expect fun sveVectorBits(): Int?
