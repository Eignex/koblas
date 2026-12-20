package com.eignex.koblas.internal.engine

import com.eignex.koblas.KoblasEngine
import com.eignex.koblas.Vendor
import com.eignex.koblas.internal.host.HostBlas
import com.eignex.koblas.internal.jvm.JvmBackend

/** Owned JVM kernels, with eligible host calls when native access and a vendor are available. */
internal actual fun platformEngine(): KoblasEngine = JvmBackend.default

/** Owned JVM kernels under the measured cutoffs, without looking up a host library. */
internal actual fun ownedEngine(): KoblasEngine = JvmBackend.owned

internal actual fun platformEngineSetting(): String? = System.getProperty(
    "koblas.engine",
) ?: System.getenv("KOBLAS_ENGINE")

internal actual fun simdBackend(): KoblasEngine? = JvmBackend.simd

internal actual fun openVendor(vendor: Vendor): HostBlas? = JvmBackend.open(vendor)
