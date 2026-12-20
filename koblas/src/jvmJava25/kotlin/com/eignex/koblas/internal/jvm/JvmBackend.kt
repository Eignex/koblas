package com.eignex.koblas.internal.jvm

import com.eignex.koblas.KoblasEngine
import com.eignex.koblas.Vendor
import com.eignex.koblas.internal.engine.*
import com.eignex.koblas.internal.host.HostBlas
import com.eignex.koblas.internal.jvm25.host.*
import com.eignex.koblas.internal.jvm25.simd.*

/** Desktop implementation selected by the multi-release JAR on JDK 25 or later. */
internal object JvmBackend {
    val simd: KoblasEngine? get() =
        if (simdAvailable) KoblasEngine("jvm-simd", simdKernels) else null

    val default: KoblasEngine get() =
        standardEngine(EngineRuntime.Jvm, JvmBackend::class.java.module.isNativeAccessEnabled)

    val owned: KoblasEngine
        get() = standardEngine(EngineRuntime.Jvm, vendorLookup = false)

    fun open(vendor: Vendor): HostBlas? = JvmVendorLibrary.open(vendor)?.let(::JvmVendorBlas)
}
