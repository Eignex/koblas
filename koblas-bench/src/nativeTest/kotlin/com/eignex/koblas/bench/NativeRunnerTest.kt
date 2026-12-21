// The backtick test name exemption excludes nativeTest.
@file:Suppress("FunctionNaming")

package com.eignex.koblas.bench

import kotlin.test.Test
import kotlin.test.assertEquals

/** Synthetic durations keep sample accounting independent of host speed. */
class NativeRunnerTest {
    /** The last batch crosses the deadline and contributes all of its operations. */
    @Test
    fun `a sample combines timed batches until it reaches the target`() {
        val durations = listOf(50L, 70L, 90L).iterator()

        val sample = measureSample(200L, 10) { Batch(durations.next(), it.toDouble()) }

        assertEquals(7.0, sample.nanosPerOperation)
        assertEquals(30.0, sample.sink)
    }

    /** A fast operation can exceed the integer range across many bounded batches. */
    @Test
    fun `a fast sample counts more operations than fit in an integer`() {
        val sample = measureSample(3_000_000_000L, 1_000_000) { Batch(it.toLong(), 1.0) }

        assertEquals(1.0, sample.nanosPerOperation)
        assertEquals(3000.0, sample.sink)
    }
}
