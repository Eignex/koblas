package com.eignex.koblas.internal.operations

import com.eignex.koblas.*
import com.eignex.koblas.dense.*
import com.eignex.koblas.internal.storage.*
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class StagingTest {
    @Test
    fun `disjoint rectangles of one parent agree with the reference`() = withRegionEngines { blas ->
        val parent = paddedRegion(12, 12)
        val panel = parent.view(4, 0, 8, 4)
        val beside = parent.view(0, 4, 4, 8)
        val triangle = parent.view(0, 0, 4, 4)
        val trailing = parent.view(4, 4, 8, 8)
        val expectedTrailing = contiguousCopy(trailing)
        val expectedBeside = contiguousCopy(beside)
        ReferenceBlas.syrk(-1.0, contiguousCopy(panel), false, 1.0, expectedTrailing)
        ReferenceBlas.gemm(0.5, contiguousCopy(panel), false, contiguousCopy(beside), false, 1.0, expectedTrailing)
        ReferenceBlas.trsm(contiguousCopy(triangle), expectedBeside, lower = true)
        val before = parent.values.copyOf()

        blas.syrk(-1.0, panel, false, 1.0, trailing)
        blas.gemm(0.5, panel, false, beside, false, 1.0, trailing)
        assertRegionAgreesWithReference(expectedTrailing, trailing, before, "trailing")
        val afterProducts = parent.values.copyOf()
        blas.trsm(triangle, beside, lower = true)

        assertRegionAgreesWithReference(expectedBeside, beside, afterProducts, "beside")
    }

    @Test
    fun `windows overlap only where they share an addressed entry`() {
        val backing = DoubleArray(32)
        val other = DoubleArray(32)

        assertTrue(windowsOverlap(backing, 0, 8, 2, backing, 4, 4, 2))
        assertFalse(windowsOverlap(backing, 0, 8, 2, backing, 1, 8, 2))
        assertTrue(windowsOverlap(backing, 31, 4, -3, backing, 22, 2, 1))
        assertFalse(windowsOverlap(backing, 0, 8, 1, other, 0, 8, 1))
    }

    @Test
    fun `shared buffer copy preserves the snapshot sequence and padding`() {
        for (engine in listOfNotNull(KoblasEngine.scalar, KoblasEngine.simd, koblas)) {
            for ((sourceOffset, destinationOffset, stride) in listOf(
                Triple(0, 1, 2),
                Triple(8, 9, -2),
                Triple(0, 5, 1),
                Triple(0, 1, 1),
                Triple(1, 0, 1),
                Triple(2, 7, 1),
                Triple(9, 8, -1),
            )) {
                val backing = DoubleArray(14) { it + 0.25 }
                val source = DenseVector.wrap(backing, sourceOffset, 5, stride)
                val destination = DenseVector.wrap(backing, destinationOffset, 5, stride)
                val expected = backing.copyOf()
                val snapshot = source.toDoubleArray()
                for (i in snapshot.indices) expected[destinationOffset + i * stride] = snapshot[i]

                engine.copy(source, destination)

                assertContentEquals(expected, backing)
            }
        }
    }
}
