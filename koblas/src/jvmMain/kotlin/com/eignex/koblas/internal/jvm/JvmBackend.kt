package com.eignex.koblas.internal.jvm

import com.eignex.koblas.KoblasEngine
import com.eignex.koblas.Vendor
import com.eignex.koblas.internal.engine.scalarEngine
import com.eignex.koblas.internal.host.HostBlas

/** Portable entry points replaced by the multi-release JAR on desktop JDK 25 or later. */
internal object JvmBackend {
    val simd: KoblasEngine? get() = null

    @Suppress("UNUSED_PARAMETER") // Matches the desktop selection entry point.
    fun engine(vendorLookup: Boolean): KoblasEngine = scalarEngine

    @Suppress("UNUSED_PARAMETER", "FunctionOnlyReturningConstant") // Matches the desktop selection entry point.
    fun open(vendor: Vendor): HostBlas? = null
}
