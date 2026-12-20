package com.eignex.koblas.internal.engine

import com.eignex.koblas.KoblasEngine
import com.eignex.koblas.Vendor
import com.eignex.koblas.internal.host.HostBlas
import com.eignex.koblas.internal.kernels.ScalarKernelSet

/**
 * Explicit names select only the requested source, with portable coverage for missing vendor operations.
 * Without a setting the owned kernels are selected, so no host library is looked up unless one is asked for.
 */
internal fun engineFromSetting(
    setting: String?,
    automatic: () -> KoblasEngine = ::platformEngine,
    owned: () -> KoblasEngine = ::ownedEngine,
    simd: () -> KoblasEngine? = { simdEngine },
    openHost: (Vendor) -> HostBlas? = ::openVendor,
): KoblasEngine {
    val name = setting?.trim()?.lowercase() ?: "owned"
    return when (name) {
        "owned" -> owned()

        "auto" -> automatic()

        "scalar" -> scalarEngine

        "simd" -> checkNotNull(simd()) {
            "Koblas engine 'simd' requires JDK 25+, the Vector API module and C2 compilation"
        }

        else -> {
            val vendor = requireNotNull(Vendor.entries.firstOrNull { it.vendorName.lowercase() == name }) {
                "Unknown Koblas engine '$setting'; expected owned, auto, scalar, simd, " +
                    Vendor.entries.joinToString { it.vendorName.lowercase() }
            }
            checkNotNull(
                configuredVendorEngine(vendor, openHost),
            ) { "Koblas engine '$name' is unavailable on this platform" }
        }
    }
}

/** Named selection keeps exactly one host, with portable coverage for operations it does not export. */
internal fun configuredVendorEngine(
    vendor: Vendor,
    openHost: (Vendor) -> HostBlas? = ::openVendor,
): KoblasEngine? = openHost(vendor)?.let { KoblasEngine(vendor.vendorName.lowercase(), ScalarKernelSet, host = it) }

/** Exact vendor engine without portable fallback for unexported routines. */
internal fun exactVendorEngine(
    vendor: Vendor,
    openHost: (Vendor) -> HostBlas? = ::openVendor,
): KoblasEngine? = openHost(vendor)?.let { KoblasEngine(it.name, roles = null, host = it, id = it.id) }

/**
 * Owned kernels under the platform's measured cutoffs. With [vendorLookup], compatible libraries are tried in
 * order and the first available one is kept for the life of the engine; without it none is looked up.
 */
internal fun standardEngine(
    runtime: EngineRuntime,
    vendorLookup: Boolean = true,
    host: HostPlatform = hostPlatform(),
    owned: KoblasEngine? = simdEngine,
    openHost: (Vendor) -> HostBlas? = ::openVendor,
): KoblasEngine {
    if (host.architecture == Architecture.Other) return scalarEngine
    val selected = if (vendorLookup) vendorOrder(runtime, host).firstNotNullOfOrNull(openHost) else null
    if (selected == null && owned == null) return scalarEngine
    return KoblasEngine(
        if (vendorLookup) "auto-${selected?.id ?: "owned"}" else "owned",
        owned?.roles ?: ScalarKernelSet,
        selected,
        EngineTuning(runtime, host, selected?.vendor, ownedSimd = owned != null),
    )
}

internal fun vendorOrder(runtime: EngineRuntime, platform: HostPlatform): List<Vendor> = when {
    platform.architecture == Architecture.Other -> emptyList()

    platform.operatingSystem == OperatingSystem.MacOs -> listOf(Vendor.Accelerate)

    platform.operatingSystem == OperatingSystem.Other -> emptyList()

    platform.architecture == Architecture.Arm64 -> listOfNotNull(
        Vendor.OpenBlas,
        Vendor.ArmPl.takeIf { runtime == EngineRuntime.Jvm },
    )

    else -> (
        if (platform.cpuClass == CpuClass.Avx512) {
            listOf(Vendor.OneMkl, Vendor.OpenBlas)
        } else {
            listOf(Vendor.OpenBlas, Vendor.OneMkl)
        }
        ) + listOfNotNull(Vendor.Aocl.takeIf { runtime == EngineRuntime.Jvm })
}

/** Drive rooted and UNC paths are independent of the current directory and the current drive. */
internal fun String.isWindowsAbsolutePath(): Boolean =
    (length >= 3 && this[0].isLetter() && this[1] == ':' && this[2] == '/') ||
        (startsWith("//") && split('/').filter { it.isNotEmpty() }.size >= 2)

/**
 * Stands in for the user's home directory inside a vendor's candidate library path.
 *
 * Outside [Vendor] because its entries are constructed before a companion of their own class is initialized,
 * and outside the public package so the JVM facade a file-level constant needs is not published.
 */
internal const val USER_HOME: String = "{home}"

internal expect fun platformEngine(): KoblasEngine
internal expect fun ownedEngine(): KoblasEngine
internal expect fun platformEngineSetting(): String?
internal expect fun simdBackend(): KoblasEngine?
internal expect fun openVendor(vendor: Vendor): HostBlas?

internal val scalarEngine: KoblasEngine = KoblasEngine("scalar", ScalarKernelSet, id = "portable")
internal val simdEngine: KoblasEngine? by lazy { simdBackend() }
