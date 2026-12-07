package com.eignex.koblas.internal.operations

import com.eignex.koblas.*
import com.eignex.koblas.testutil.allocation.*

/**
 * A vector view a caller builds per call costs at most its own descriptor. Each view escapes into a sink, so
 * it is allocated under every compiler; what the check bounds is anything its validation allocates beside it,
 * measured against an object with the same fields rather than an assumed header layout.
 */
internal object ViewFactoryAllocationCheck {
    @Volatile
    private var sink: Any? = null

    private class SameFields(val values: DoubleArray, val offset: Int, val size: Int, val stride: Int)

    @JvmStatic
    fun main(args: Array<String>) {
        val buffer = DoubleArray(64) { it * 0.5 }
        val whole = DenseVector.wrap(buffer)
        // The baseline escapes through a volatile field and allocates in every window, so it has no floor.
        val descriptor = measure(Double.POSITIVE_INFINITY) { sink = SameFields(buffer, 0, buffer.size, 1) }
        assertDescriptorOnly("wrapped buffer", descriptor) { sink = DenseVector.wrap(buffer) }
        assertDescriptorOnly("wrapped window", descriptor) { sink = DenseVector.wrap(buffer, 3, 20, 2) }
        assertDescriptorOnly("logical view", descriptor) { sink = whole.view(5, 16) }
    }

    private fun measure(expected: Double, block: () -> Unit): Double {
        val probe = AllocationProbe {
            block()
            0.0
        }
        return bytesPerCall(probe, expected, warmup = 20_000, iterations = 2_000, windows = 8)
    }

    private fun assertDescriptorOnly(name: String, descriptor: Double, block: () -> Unit) {
        val bytes = measure(descriptor, block)
        check(bytes <= descriptor) { "$name allocated $bytes B per call against a $descriptor B descriptor" }
        println("$name allocated $bytes B per call against a $descriptor B descriptor")
    }
}
