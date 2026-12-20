@file:OptIn(kotlinx.cinterop.ExperimentalForeignApi::class)

package com.eignex.koblas.internal.engine

import com.eignex.koblas.KoblasEngine
import com.eignex.koblas.Vendor
import com.eignex.koblas.internal.host.HostBlas
import com.eignex.koblas.internal.host.NativeVendorBlas
import kotlinx.cinterop.toKString
import platform.posix.getenv

internal actual fun simdBackend(): KoblasEngine? = null

/** Keep one host vendor with portable coverage when no library is available. */
internal actual fun platformEngine(): KoblasEngine = standardEngine(EngineRuntime.Native)

/** Kotlin/Native owns no SIMD kernels, so without a host library this is the portable engine. */
internal actual fun ownedEngine(): KoblasEngine = standardEngine(EngineRuntime.Native, vendorLookup = false)

internal actual fun platformEngineSetting(): String? = getenv("KOBLAS_ENGINE")?.toKString()

internal actual fun openVendor(vendor: Vendor): HostBlas? = NativeVendorBlas.open(vendor)
