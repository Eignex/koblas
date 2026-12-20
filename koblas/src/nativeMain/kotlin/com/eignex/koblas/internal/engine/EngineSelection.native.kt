@file:OptIn(kotlinx.cinterop.ExperimentalForeignApi::class)

package com.eignex.koblas.internal.engine

import com.eignex.koblas.KoblasEngine
import com.eignex.koblas.Vendor
import com.eignex.koblas.internal.host.HostBlas
import com.eignex.koblas.internal.host.NativeVendorBlas
import kotlinx.cinterop.toKString
import platform.posix.getenv

internal actual fun simdBackend(): KoblasEngine? = null

/** Native has no owned SIMD kernels, so the default needs no platform probe. */
internal actual fun platformEngine(vendorLookup: Boolean): KoblasEngine =
    if (vendorLookup) standardEngine(EngineRuntime.Native) else scalarEngine

internal actual fun platformEngineSetting(): String? = getenv("KOBLAS_ENGINE")?.toKString()

internal actual fun openVendor(vendor: Vendor): HostBlas? = NativeVendorBlas.open(vendor)
