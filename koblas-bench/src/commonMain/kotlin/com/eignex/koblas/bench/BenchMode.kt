package com.eignex.koblas.bench

import com.eignex.koblas.KoblasEngine
import com.eignex.koblas.Vendor

/**
 * Parsed benchmark mode naming one runtime and either an owned/automatic selection or an exact vendor.
 *
 * A name keeps its meaning when the shared default changes.
 */
internal data class BenchMode(
    val raw: String,
    val jvm: Boolean,
    val vendor: Vendor? = null,
    val needsVectorModule: Boolean = false,
) {
    companion object {
        private const val JVM_VENDOR_PREFIX = "jvm-vendor-"
        private const val NATIVE_VENDOR_PREFIX = "native-vendor-"
        private val vectorJvmModes = setOf("jvm-simd", "jvm-owned", "jvm-auto")
        private val jvmEngineModes = vectorJvmModes + setOf("jvm-scalar", "jvm-auto-no-simd")
        private val nativeEngineModes = setOf("native", "native-auto")

        fun parse(raw: String): BenchMode = when {
            raw in jvmEngineModes -> BenchMode(raw, jvm = true, needsVectorModule = raw in vectorJvmModes)
            raw in nativeEngineModes -> BenchMode(raw, jvm = false)
            raw.startsWith(JVM_VENDOR_PREFIX) ->
                BenchMode(raw, jvm = true, vendor = parseVendor(raw, JVM_VENDOR_PREFIX))
            raw.startsWith(NATIVE_VENDOR_PREFIX) ->
                BenchMode(raw, jvm = false, vendor = parseVendor(raw, NATIVE_VENDOR_PREFIX))
            else -> throw IllegalArgumentException("Unknown mode $raw")
        }

        private fun parseVendor(mode: String, prefix: String): Vendor {
            val name = mode.removePrefix(prefix)
            return Vendor.entries.singleOrNull { it.name.lowercase() == name }
                ?: throw IllegalArgumentException(
                    "unknown vendor in mode $mode; expected one of ${Vendor.entries.map { it.name.lowercase() }}",
                )
        }
    }
}

/**
 * Admission result for one benchmark case on one arm, without allocating workload fixtures.
 *
 * Rejected arms leave the row untimed so measurements remain attributable to the requested implementation.
 */
internal sealed interface ArmAdmission {
    class Accepted(val kernel: String, val provider: String, val timingMode: String) : ArmAdmission
    class Declined(val reason: String) : ArmAdmission
}

internal fun admitArm(case: BenchCase, engine: KoblasEngine, vendor: Boolean): ArmAdmission {
    if (!vendor) {
        return ArmAdmission.Accepted(
            kernel = "${engine.name}/${case.operation}",
            provider = case.routingKey().provider(engine),
            timingMode = timingMode(case),
        )
    }
    val host = engine.host ?: return ArmAdmission.Declined("Backend has no vendor")
    val operation = case.implementation
    if (operation !in host.implementations) return ArmAdmission.Declined("Backend does not supply $operation")
    return ArmAdmission.Accepted(
        kernel = "${engine.vendor!!.vendorName}/$operation",
        provider = engine.name,
        timingMode = timingMode(case),
    )
}

/** Both runners resolve an exact vendor separately from the platform's owned engines. */
internal fun benchmarkEngine(mode: BenchMode): KoblasEngine {
    val vendor = mode.vendor ?: return resolveEngine(mode)
    return KoblasEngine.exactVendor(vendor)
        ?: error("requested vendor ${vendor.vendorName} is not installed; it cannot be benchmarked on this host")
}
