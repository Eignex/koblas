package com.eignex.koblas.testutil.allocation

import com.sun.management.ThreadMXBean
import java.lang.management.ManagementFactory
import kotlin.test.assertTrue

private val bean = ManagementFactory.getThreadMXBean() as ThreadMXBean

/** Holds each block's result so escape analysis cannot delete the allocation being measured. */
private var allocationSink: Any? = null

// Allow for instrumentation, boxing and JIT noise.
internal const val FLOOR_BYTES = 64.0

internal const val ARRAY_HEADER_BYTES = 16

internal class AllocationCase(
    private val name: String,
    private val iterations: Int,
    private val budget: Double = FLOOR_BYTES,
    private val probe: () -> Any?,
) {
    fun assertWithinBudget() {
        val bytes = bytesPerIteration(iterations, budget, block = probe)

        assertTrue(bytes <= budget, "$name allocated $bytes B per call against $budget")
    }

    override fun toString(): String = name
}

internal fun parameterRows(cases: List<AllocationCase>): List<Array<Any>> = cases.map { arrayOf<Any>(it) }

// Keep the iteration index out of the callback so boxing it cannot inflate the measurement.
internal fun bytesPerIteration(
    iterations: Int,
    expected: Double,
    warmup: Int = 200,
    windows: Int = 5,
    block: () -> Any?,
): Double {
    repeat(warmup) { allocationSink = block() }
    val id = Thread.currentThread().threadId()
    var best = Double.MAX_VALUE
    var taken = 0
    while (taken < windows || (best > expected && taken < MAX_WINDOWS)) {
        val before = bean.getThreadAllocatedBytes(id)
        repeat(iterations) { allocationSink = block() }
        val after = bean.getThreadAllocatedBytes(id)
        best = minOf(best, (after - before).toDouble() / iterations)
        taken++
    }
    if (best > expected) println("allocation probe gave up after $taken windows at $best B per call")
    return best
}

private const val MAX_WINDOWS = 400

// A primitive result avoids boxing when the probe cannot be inlined.
internal fun interface AllocationProbe {
    fun run(): Double
}

@Volatile
private var probeSink = 0.0

// Take the best window to exclude compilation and safepoint noise. Keep sampling up to MAX_WINDOWS because C2
// may still be compiling after warmup.
internal fun bytesPerCall(
    block: AllocationProbe,
    expected: Double,
    warmup: Int,
    iterations: Int,
    windows: Int,
): Double {
    repeat(warmup) { probeSink = block.run() }
    val id = Thread.currentThread().threadId()
    var best = Double.MAX_VALUE
    var taken = 0
    while (taken < windows || (best > expected && taken < MAX_WINDOWS)) {
        val before = bean.getThreadAllocatedBytes(id)
        repeat(iterations) { probeSink = block.run() }
        val after = bean.getThreadAllocatedBytes(id)
        best = minOf(best, (after - before).toDouble() / iterations)
        taken++
    }
    if (best > expected) println("allocation probe gave up after $taken windows at $best B per call")
    return best
}
