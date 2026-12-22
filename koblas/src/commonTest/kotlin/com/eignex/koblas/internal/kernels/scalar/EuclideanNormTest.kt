package com.eignex.koblas.internal.kernels.scalar

import kotlin.math.nextUp
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertEquals

class EuclideanNormTest {
    @Test
    fun `adjacent components straddle the norm overflow boundary`() {
        // The exact squared norms lie on opposite sides of (2^1024 - 2^970)^2.
        val large = 1.7976931348622876e308
        val small = 3.1864997781784966e301
        for (stride in intArrayOf(1, -1)) {
            val offset = if (stride == 1) 0 else 1
            val below = doubleArrayOf(large, small)
            val above = doubleArrayOf(large, small.nextUp())

            val finite = ScalarVectorKernels.nrm2(below, offset, below.size, stride)
            val overflow = ScalarVectorKernels.nrm2(above, offset, above.size, stride)

            assertEquals(Double.MAX_VALUE, finite)
            assertEquals(Double.POSITIVE_INFINITY, overflow)
        }
    }

    @Test
    fun `several large components keep a representable norm in either direction`() {
        // The exact sum of squares is just below Double.MAX_VALUE squared.
        val input = doubleArrayOf(
            1.2776959702131482e307, 9.2518741948561891e307, 1.2833031752702812e308,
            3.3624054158142582e307, 7.7426031447562626e307,
        )

        for (stride in intArrayOf(1, -1)) {
            val offset = if (stride == 1) 0 else input.lastIndex
            val actual = ScalarVectorKernels.nrm2(input, offset, input.size, stride)

            assertEquals(Double.MAX_VALUE, actual, absoluteTolerance = Double.MAX_VALUE * 1e-15)
        }
    }

    @Test
    fun `an unrepresentable norm still overflows`() {
        val input = doubleArrayOf(Double.MAX_VALUE, 2.0e300)

        val actual = ScalarVectorKernels.nrm2(input, 0, input.size)

        assertEquals(Double.POSITIVE_INFINITY, actual)
    }

    @Test
    fun `a dominant component and many small squares keep a finite norm near overflow`() {
        val large = Double.MAX_VALUE * (1.0 - 8e-12)
        val input = DoubleArray(100_001) { large * 1.1e-8 }
        input[0] = large
        val expected = large * sqrt(1.0 + (input.size - 1) * 1.1e-8 * 1.1e-8)

        for (stride in intArrayOf(1, -1)) {
            val offset = if (stride == 1) 0 else input.lastIndex
            val actual = ScalarVectorKernels.nrm2(input, offset, input.size, stride)

            assertEquals(expected, actual, absoluteTolerance = expected * 1e-15)
        }
    }

    @Test
    fun `rescaling preserves a norm at the largest finite value`() {
        val input = doubleArrayOf(2.157231761834779e304, 1.797693121918925e308)

        val actual = ScalarVectorKernels.nrm2(input, 0, input.size)

        assertEquals(Double.MAX_VALUE, actual, absoluteTolerance = Double.MAX_VALUE * 1e-15)
    }

    @Test
    fun `the norm rescales components whose squares exceed the exponent range`() {
        for (scale in doubleArrayOf(1e200, 1e-200, Double.MIN_VALUE)) {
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
