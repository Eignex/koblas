package com.eignex.koblas.bench

import com.eignex.koblas.internal.engine.CpuClass
import com.eignex.koblas.internal.engine.hostPlatform
import com.sun.management.HotSpotDiagnosticMXBean
import java.lang.management.ManagementFactory

/** The scalar arm omits the Vector API module but must report the same active VM width. */
internal actual fun sveVectorBits(): Int? {
    if (hostPlatform().cpuClass != CpuClass.Sve) return null
    return try {
        val vm = ManagementFactory.getPlatformMXBean(HotSpotDiagnosticMXBean::class.java)
        if (vm?.getVMOption("UseSVE")?.value?.toIntOrNull()?.let { it > 0 } == true) {
            vm.getVMOption("MaxVectorSize").value.toIntOrNull()?.times(8)
        } else {
            null
        }
    } catch (_: IllegalArgumentException) {
        null
    }
}
