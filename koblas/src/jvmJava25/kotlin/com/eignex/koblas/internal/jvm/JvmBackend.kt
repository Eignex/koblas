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

    fun engine(vendorLookup: Boolean): KoblasEngine =
        standardEngine(EngineRuntime.Jvm, vendorLookup && JvmBackend::class.java.module.isNativeAccessEnabled)

    fun open(vendor: Vendor): HostBlas? = JvmVendorLibrary.open(vendor)?.let(::JvmVendorBlas)
}
