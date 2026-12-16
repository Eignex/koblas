package com.eignex.koblas.internal.jvm

import com.eignex.koblas.*
import com.eignex.koblas.internal.engine.*
import com.eignex.koblas.internal.jvm25.host.*
import com.eignex.koblas.internal.jvm25.simd.*
import com.eignex.koblas.internal.kernels.KernelProvider

/** Desktop implementation selected by the multi-release JAR on JDK 25 or later. */
internal object JvmBackend {
    val simd: BuiltinEngine? get() =
        if (simdAvailable) BuiltinEngine("jvm-simd", simdKernels) else null

    val default: KernelProvider get() =
        standardEngine(EngineRuntime.Jvm, JvmBackend::class.java.module.isNativeAccessEnabled)

    // The owned default keeps indexed-dot rounding independent of the JVM vector width.
    val owned: KernelProvider
        get() = standardEngine(EngineRuntime.Jvm, vendorLookup = false, portableIndexedDot = true)

    fun open(vendor: Vendor): KernelProvider? = JvmVendorLibrary.open(vendor)?.let(::JvmVendorBlas)
}
