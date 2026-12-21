package com.eignex.koblas.internal.host

import com.eignex.koblas.*

internal enum class ThreadEvidence {
    Confirmed,
    Unconfirmed,
}

internal enum class ThreadControl(
    val setter: String?,
    val getter: String?,
    // Serial ArmPL omits the OpenMP runtime and its thread controls.
    val absenceMeansSerial: Boolean = false,
    // OpenBLAS can start its worker pool at load time, before the setter runs.
    val loadVariable: String? = null,
) {
    Mkl("MKL_Set_Num_Threads", "MKL_Get_Max_Threads"),
    OpenBlas("openblas_set_num_threads", "openblas_get_num_threads", loadVariable = "OPENBLAS_NUM_THREADS"),
    Blis("bli_thread_set_num_threads", "bli_thread_get_num_threads"),
    OpenMp("omp_set_num_threads", "omp_get_max_threads", absenceMeansSerial = true),
    Environment(null, null),
    ;

    /** A parallel ArmPL build may hide its dependency's controls on Windows; absence cannot prove it serial. */
    fun permitsAbsentControl(candidate: String): Boolean {
        val fileName = candidate.replace('\\', '/').substringAfterLast('/').lowercase()
        return absenceMeansSerial && "_mp" !in fileName
    }
}

// Accelerate has no thread-count query, so this limit remains unconfirmed.
internal const val ACCELERATE_THREAD_LIMIT: String = "VECLIB_MAXIMUM_THREADS"

// Small probes can pass under both LP64 and ILP64, so check build metadata before calling BLAS.
internal fun declaresWideIntegers(configuration: String): Boolean {
    val text = configuration.uppercase()
    return "USE64BITINT" in text || "INT64" in text || "ILP64" in text
}

// BLIS can use 64-bit internal integers behind a 32-bit BLAS interface. Query the interface width.
internal const val BLIS_INTEGER_WIDTH: String = "bli_info_get_blas_int_type_size"

internal const val LP64_INTEGER_BITS: Int = 32

internal const val MKL_LP64: Int = 0

// All intermediate results are exactly representable, so the probes need no tolerance.
internal object AbiProbe {
    val x: DoubleArray get() = doubleArrayOf(1.0, 2.0, 3.0, 4.0)

    val y: DoubleArray get() = doubleArrayOf(1.0, 1.0, 1.0, 1.0)

    const val DOT: Double = 10.0

    val identity: DoubleArray get() = doubleArrayOf(1.0, 0.0, 0.0, 1.0)

    val operand: DoubleArray get() = doubleArrayOf(1.0, 2.0, 3.0, 4.0)
}

internal const val MKL_SEQUENTIAL: Int = 1

internal const val VERSION_BUFFER: Int = 256

/** Missing symbols return null or make void calls a no-op. */
internal interface AdmissionCalls {
    val vendor: Vendor

    val candidate: String

    val version: String

    fun callIntToInt(name: String, argument: Int): Int?

    fun callIntToUnit(name: String, argument: Int)

    fun callToInt(name: String): Int?

    fun callIntoBuffer(name: String, size: Int): String?

    fun callToString(name: String): String?

    fun setEnvironmentVariable(name: String, value: String)

    fun holdThisThread()

    fun knownAnswersMatch(): Boolean
}

// Select the oneMKL integer interface before any other call. Arithmetic probes can lock in the threading
// layer, so configure it first and verify the count afterwards.
internal fun AdmissionCalls.admit(): ThreadEvidence? {
    if (!establishIntegerInterface()) return null
    enforceSingleThread()
    if (!verifiedAbi()) return null
    return confirmSingleThread()
}

// The setter returns the active interface, which another caller may already have fixed.
private fun AdmissionCalls.establishIntegerInterface(): Boolean =
    vendor != Vendor.OneMkl || callIntToInt("MKL_Set_Interface_Layer", MKL_LP64) == MKL_LP64

private fun AdmissionCalls.enforceSingleThread() {
    if (vendor.threadControl == ThreadControl.Environment) setEnvironmentVariable(ACCELERATE_THREAD_LIMIT, "1")
    if (vendor.threadControl == ThreadControl.Mkl) {
        callIntToInt("MKL_Set_Threading_Layer", MKL_SEQUENTIAL)
        callIntToUnit("MKL_Set_Dynamic", 0)
    }
    // Apply the setter even if this thread already configured a rejected candidate of the same vendor.
    holdThisThread()
}

private fun AdmissionCalls.verifiedAbi(): Boolean {
    if (declaresWideIntegers(version)) return false
    val width = callToInt(BLIS_INTEGER_WIDTH)
    if (width != null && width != LP64_INTEGER_BITS) return false
    return knownAnswersMatch()
}

private fun AdmissionCalls.confirmSingleThread(): ThreadEvidence? {
    val control = vendor.threadControl
    val getter = control.getter ?: return ThreadEvidence.Unconfirmed
    val count = callToInt(getter)
    return when {
        count == null -> ThreadEvidence.Confirmed.takeIf { control.permitsAbsentControl(candidate) }
        count == 1 -> ThreadEvidence.Confirmed
        else -> null
    }
}

internal fun AdmissionCalls.readVersion(): String = callIntoBuffer("MKL_Get_Version_String", VERSION_BUFFER).nonBlank()
    ?: callToString("openblas_get_config").nonBlank()
    ?: callToString("bli_info_get_version_str").nonBlank()
    ?: if (vendor == Vendor.Accelerate) "system framework" else "unreported"

private fun String?.nonBlank(): String? = this?.trim()?.ifEmpty { null }
