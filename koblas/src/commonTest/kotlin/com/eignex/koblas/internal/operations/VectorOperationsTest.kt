package com.eignex.koblas.internal.operations

import com.eignex.koblas.*
import com.eignex.koblas.internal.kernels.*
import com.eignex.koblas.internal.kernels.scalar.ScalarEngine
import kotlin.test.*

class VectorOperationsTest {
    @Test
    fun `public engine wrappers delegate vector operations`() {
        val engine = object : KoblasEngine by KoblasEngine.scalar {}
        val a = doubleArrayOf(1.0, -2.0, 3.0)
        val b = doubleArrayOf(2.0, 0.5, -1.0)

        assertClose(KoblasEngine.scalar.dot(3, a, b), engine.dot(3, a, b), "dot")
        assertClose(KoblasEngine.scalar.nrm2(3, a), engine.nrm2(3, a), "nrm2")
        assertClose(KoblasEngine.scalar.asum(3, a), engine.asum(3, a), "asum")
        assertClose(KoblasEngine.scalar.sum(3, a), engine.sum(3, a), "sum")
        assertEquals(KoblasEngine.scalar.iamax(3, a), engine.iamax(3, a))
    }

    @Test
    fun `scale agrees with the scalar reference across strides`() {
        val values = doubleArrayOf(1.5, 0.0, -2.0, 3.25)
        for (alpha in doubleArrayOf(-2.0, 0.0, 1.0)) {
            for (destination in mutationOperands(values)) {
                val expected = values.copyOf()
                KoblasEngine.scalar.kernels.vectorKernels.scale(expected, 0, alpha, expected.size)

                koblas.scale(destination, alpha)

                assertClose(expected, destination.toDoubleArray(), "vector scale")
            }
        }
    }

    @Test
    fun `axpy agrees with the scalar reference across strides`() {
        val x = doubleArrayOf(1.5, 0.0, -2.0, 3.25)
        val y = doubleArrayOf(0.0, 2.5, 1.0, -1.5)
        for (source in mutationOperands(x)) {
            for (destination in mutationOperands(y)) {
                val expected = y.copyOf()
                KoblasEngine.scalar.kernels.vectorKernels.axpy(expected, 0, -1.5, x, 0, x.size)

                koblas.axpy(-1.5, source, destination)

                assertAxpyAgreesWithReference(expected, destination.toDoubleArray())
            }
        }
    }

    @Test
    fun `identical mapping axpy agrees with the scalar snapshot reference`() {
        val inputs = doubleArrayOf(
            1.5e200,
            -1.5e200,
            0.75,
            -0.0,
            0.0,
            Double.POSITIVE_INFINITY,
            Double.NEGATIVE_INFINITY,
            Double.NaN,
        )
        for (alpha in doubleArrayOf(0.0, -0.0, 0.75, -1.0)) {
            for ((source, destination) in identicalDenseMappings()) {
                for (i in 0 until source.size) source[i] = inputs[i % inputs.size]
                val expected = source.values.copyOf()
                KoblasEngine.scalar.kernels.vectorKernels.axpy(
                    expected,
                    destination.offset,
                    alpha,
                    source.toDoubleArray(),
                    0,
                    source.size,
                    destination.stride,
                )

                koblas.axpy(alpha, source, destination)

                assertAxpyAgreesWithReference(expected, source.values)
            }
        }
    }

    @Test
    fun `reversed overlapping axpy agrees with the scalar snapshot reference`() {
        val backing = DoubleArray(12) { it + 0.25 }
        val source = DenseVector.wrap(backing, 2, 5)
        val destination = DenseVector.wrap(backing, 6, 5, -1)
        val expected = backing.copyOf()
        KoblasEngine.scalar.kernels.vectorKernels.axpy(expected, 6, 0.75, source.toDoubleArray(), 0, 5, -1)

        koblas.axpy(0.75, source, destination)

        assertAxpyAgreesWithReference(expected, backing)
    }

    @Test
    fun `vector operations reject out of bounds windows`() {
        assertFailsWith<DimensionMismatch> { koblas.dot(3, doubleArrayOf(1.0), doubleArrayOf(1.0, 2.0, 3.0)) }
        assertFailsWith<DimensionMismatch> { koblas.axpy(3, 1.0, doubleArrayOf(1.0, 2.0, 3.0), doubleArrayOf(1.0)) }
        assertFailsWith<IllegalArgumentException> { koblas.scale(2, 2.0, doubleArrayOf(1.0, 2.0), xStride = 0) }
        assertFailsWith<DimensionMismatch> { koblas.sum(-1, doubleArrayOf(1.0)) }
    }

    @Test
    fun `scaling a borrowed slice leaves other entries untouched`() {
        val backing = DoubleArray(8) { it + 1.0 }
        val even = DenseVector.wrap(backing, 0, 4, 2)
        val expected = backing.copyOf()
        ScalarEngine.scale(expected, 0, 2.0, 4, 2)

        koblas.scale(even, 2.0)

        assertContentEquals(expected, backing)
    }

    private fun mutationOperands(values: DoubleArray): List<DenseVector> = buildList {
        add(DenseVector.of(values))
        for (stride in intArrayOf(-3, -1, 1, 3)) {
            val backing = DoubleArray(values.size * 3 + 4) { Double.NaN }
            val offset = if (stride > 0 || values.isEmpty()) 2 else 2 + (values.size - 1) * -stride
            val view = DenseVector.wrap(backing, offset, values.size, stride)
            for (i in values.indices) view[i] = values[i]
            add(view)
        }
    }

    private fun assertAxpyAgreesWithReference(expected: DoubleArray, actual: DoubleArray) {
        assertEquals(expected.size, actual.size)
        for (i in expected.indices) {
            when {
                expected[i].isNaN() -> assertTrue(actual[i].isNaN())
                expected[i] == 0.0 -> assertEquals(expected[i].toBits(), actual[i].toBits())
                else -> assertClose(expected[i], actual[i], "axpy backing index $i")
            }
        }
    }

    private fun identicalDenseMappings(): List<Pair<DenseVector, DenseVector>> = buildList {
        for (size in intArrayOf(0, 1, 5, 129)) {
            for (sameWrapper in booleanArrayOf(false, true)) {
                val whole = DenseVector.wrap(DoubleArray(size) { it + 0.25 })
                add(whole to if (sameWrapper) whole else whole.view(0, whole.size))
                for (stride in intArrayOf(1, 3, -1, -3)) {
                    val backing = DoubleArray(3 * size + 4) { it + 0.25 }
                    val offset = if (stride > 0 || size == 0) 2 else 2 + (size - 1) * -stride
                    val source = DenseVector.wrap(backing, offset, size, stride)
                    add(source to if (sameWrapper) source else source.view(0, source.size))
                }
            }
        }
    }
}
