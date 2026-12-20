package com.eignex.koblas.internal.engine

import com.eignex.koblas.KoblasEngine
import com.eignex.koblas.Vendor
import com.eignex.koblas.internal.host.HostBlas
import com.eignex.koblas.internal.jvm.JvmBackend

internal actual fun platformEngine(vendorLookup: Boolean): KoblasEngine = JvmBackend.engine(vendorLookup)

internal actual fun platformEngineSetting(): String? = System.getProperty(
    "koblas.engine",
) ?: System.getenv("KOBLAS_ENGINE")

internal actual fun simdBackend(): KoblasEngine? = JvmBackend.simd

internal actual fun openVendor(vendor: Vendor): HostBlas? = JvmBackend.open(vendor)
