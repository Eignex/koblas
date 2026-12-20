package com.eignex.koblas.internal.kernels.scalar

import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertEquals

class EuclideanNormTest {
    @Test
    fun `the norm rescales components whose squares exceed the exponent range`() {
        for (scale in doubleArrayOf(1e200, 1e-200)) {
            val input = doubleArrayOf(3.0 * scale, 4.0 * scale)

            val actual = ScalarVectorKernels.nrm2(input, 0, input.size)

            assertEquals(5.0 * scale, actual, absoluteTolerance = scale * 1e-12)
        }
    }

    @Test
    fun `the norm rescales subnormal squares even when their sum is normal`() {
        val scale = 6e-157
        val input = DoubleArray(65_536) { scale }
        val expected = sqrt(input.size.toDouble()) * scale

        val actual = ScalarVectorKernels.nrm2(input, 0, input.size)

        assertEquals(expected, actual, absoluteTolerance = expected * 1e-12)
    }

    @Test
    fun `the norm preserves equal components across lengths`() {
        for (length in intArrayOf(16, 33, 64)) {
            for (scale in doubleArrayOf(1e200, 1e-200)) {
                val input = DoubleArray(length) { scale }
                val expected = sqrt(length.toDouble()) * scale

                val actual = ScalarVectorKernels.nrm2(input, 0, length)

                assertEquals(expected, actual, absoluteTolerance = expected * 1e-12)
            }
        }
    }
}
