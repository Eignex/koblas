package com.eignex.koblas.internal.operations

import com.eignex.koblas.internal.scheduling.applyBeta
import kotlin.test.Test
import kotlin.test.assertContentEquals

class RoutinePreparationTest {
    @Test
    fun `trivial beta factors preserve NaNs when identity and zero overwrite without reading`() {
        for (stride in intArrayOf(1, 2, -2)) {
            for (beta in doubleArrayOf(0.0, -0.0, 1.0)) {
                val offset = if (stride < 0) 5 else 1
                val before = doubleArrayOf(99.0, Double.NaN, -99.0, -0.0, 99.0, Double.NaN, -99.0)
                val expected = before.copyOf()
                if (beta == 0.0) for (i in 0 until 3) expected[offset + i * stride] = 0.0
                val actual = before.copyOf()

                applyBeta(actual, offset, 3, beta, stride)

                assertContentEquals(expected, actual, "beta=$beta stride=$stride")
            }
        }
    }
}
