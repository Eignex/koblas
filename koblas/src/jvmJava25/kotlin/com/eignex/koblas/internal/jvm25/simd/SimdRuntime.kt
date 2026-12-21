package com.eignex.koblas.internal.jvm25.simd

import com.sun.management.HotSpotDiagnosticMXBean
import jdk.incubator.vector.DoubleVector
import java.lang.management.ManagementFactory

private val diagnosticBean: HotSpotDiagnosticMXBean? = runCatching {
    ManagementFactory.getPlatformMXBean(HotSpotDiagnosticMXBean::class.java)
}.getOrNull()

/**
 * HotSpot's `UseFMA` reflects CPU support and explicit disabling. Without it, Vector API fused operations
 * emulate single rounding with expensive exact arithmetic per lane, so kernels use separate multiply and add.
 */
internal val hardwareFusedMultiplyAdd: Boolean = hardwareFmaAvailable(
    runCatching { diagnosticBean?.getVMOption("UseFMA")?.value }.getOrNull(),
)

/**
 * Accept only HotSpot's enabled `UseFMA` value. Unknown flags or runtimes fall back to unfused
 * arithmetic: a false positive would invoke the expensive software FMA fallback.
 *
 * Separate parsing allows both answers to be tested in one process.
 */
internal fun hardwareFmaAvailable(useFma: String?): Boolean = useFma == "true"

/**
 * Fuse only when [hardwareFusedMultiplyAdd] permits it. Kotlin inlining keeps the returned [DoubleVector]
 * in its caller: a JIT refusal to inline would otherwise allocate a vector per loop iteration.
 * It also lets the JIT fold the hardware flag to one arithmetic form.
 */
@Suppress("NOTHING_TO_INLINE")
internal inline fun multiplyAdd(x: DoubleVector, y: DoubleVector, accumulator: DoubleVector): DoubleVector =
    if (hardwareFusedMultiplyAdd) x.fma(y, accumulator) else x.mul(y).add(accumulator)

/**
 * A checked-array loop can peel to a vector boundary when HotSpot guarantees its object's alignment,
 * when G1 puts a humongous array at a region start, or for ZGC medium and large objects.
 * These use the array header layout checked here.
 * Unknown layouts keep their ordinary loop; the hint never licenses unchecked access.
 */
internal object HotSpotArrayAlignment {
    private val LANE_MASK = SIMD_SPECIES.length() - 1
    private val HEADER_BYTES = headerBytes()
    private val HEADER_ELEMENTS = HEADER_BYTES / 8
    private val MIN_ALIGNED_LENGTH = minimumAlignedLength()

    fun prefix(values: DoubleArray, offset: Int, length: Int): Int {
        if (values.size < MIN_ALIGNED_LENGTH) return 0
        return minOf(length, -(HEADER_ELEMENTS + offset) and LANE_MASK)
    }

    /** Whether this runtime and array geometry determine alignment at a vector boundary. */
    fun hasKnownAlignment(values: DoubleArray): Boolean = values.size >= MIN_ALIGNED_LENGTH

    private fun headerBytes(): Int = runCatching {
        val feature = Runtime.version().feature()
        if ((feature != 25 && feature != 27) || System.getProperty("sun.arch.data.model") != "64") {
            return@runCatching 0
        }
        // JDK 27 always compresses class pointers; the old flag is no longer queryable.
        if (feature == 27) return@runCatching 16
        val bean = diagnosticBean ?: return@runCatching 0
        val compressed = bean.getVMOption("UseCompressedClassPointers").value == "true"
        val compact = bean.getVMOption("UseCompactObjectHeaders").value == "true"
        if (compressed || compact) 16 else 24
    }.getOrDefault(0)

    private fun minimumAlignedLength(): Int {
        if (HEADER_BYTES == 0) return Int.MAX_VALUE
        val alignmentBytes = SIMD_SPECIES.vectorByteSize()
        val bean = diagnosticBean
        val objectAlignment = runCatching { bean?.getVMOption("ObjectAlignmentInBytes")?.value?.toInt() ?: 0 }
            .getOrDefault(0)
        if (objectAlignment >= alignmentBytes && objectAlignment % alignmentBytes == 0) return 0
        val gcNames = runCatching { ManagementFactory.getGarbageCollectorMXBeans().map { it.name } }
            .getOrDefault(emptyList())
        if (gcNames.any { it.startsWith("G1 ") }) {
            val regionBytes = runCatching { bean?.getVMOption("G1HeapRegionSize")?.value?.toLong() ?: 0L }
                .getOrDefault(0L)
            if (regionBytes >= alignmentBytes && regionBytes % alignmentBytes == 0L) {
                return elementsAbove(regionBytes / 2)
            }
        }
        // On the checked JDKs, ZGC objects above 256 KiB have at least 512-byte object alignment.
        if (alignmentBytes <= 512 && gcNames.any { it.startsWith("ZGC ") }) {
            return elementsAbove(256L * 1024L)
        }
        return Int.MAX_VALUE
    }

    private fun elementsAbove(thresholdBytes: Long): Int =
        ((thresholdBytes - HEADER_BYTES) / 8L + 1L).coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
}
