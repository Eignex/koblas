package com.eignex.koblas.internal.operations

import com.eignex.koblas.*
import com.eignex.koblas.dense.*
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertSame
import kotlin.test.assertTrue

class DenseMatrixOperationsTest {
    @Test
    fun `symmetric rank updates preserve a shared Cholesky buffer`() = withRegionEngines { engine ->
        for (width in intArrayOf(1, 3)) {
            val parent = paddedRegion(9, 9)
            val first = 1 + width
            val height = parent.rows - first
            val panel = parent.view(first, 1, height, width)
            val trailing = parent.view(first, first, height, height)
            val expected = contiguousCopy(trailing)
            val before = parent.values.copyOf()
            ReferenceBlas.syrk(-1.0, contiguousCopy(panel), false, 1.0, expected)

            engine.syrk(-1.0, panel, false, 1.0, trailing)

            assertRegionAgreesWithReference(expected, trailing, before, "Cholesky trailing update width=$width")
        }
    }

    @Test
    fun `symmetric rank host calls receive original arrays and defaults`() {
        val parent = paddedRegion(7, 7)
        val panel = parent.view(3, 1, 4, 2)
        val trailing = parent.view(3, 3, 4, 4)
        var calls = 0
        val host = object : RecordingBlas() {
            override fun cblasSyrk(
                alpha: Double,
                a: DoubleArray,
                aOffset: Int,
                lda: Int,
                transposeA: Boolean,
                beta: Double,
                c: DoubleArray,
                cOffset: Int,
                n: Int,
                k: Int,
                ldc: Int,
                lower: Boolean,
            ) {
                assertSame(panel.values, a)
                assertSame(trailing.values, c)
                assertEquals(panel.offset, aOffset)
                assertEquals(panel.leadingDimension, lda)
                assertEquals(trailing.offset, cOffset)
                assertEquals(trailing.leadingDimension, ldc)
                assertEquals(4, n)
                assertEquals(2, k)
                assertEquals(-1.0, alpha)
                assertEquals(1.0, beta)
                assertFalse(transposeA)
                assertTrue(lower)
                calls++
            }
        }
        val engine = engineWithHost(engineWithKernels(), host)

        engine.syrk(-1.0, panel, false, 1.0, trailing)

        assertEquals(1, calls)
    }
}
