package com.eignex.koblas.consumer

import com.eignex.koblas.*
import kotlin.math.abs

/** Checks the published dependency through its public API on each consuming runtime. */
object ConsumerCheck {
    /** Exercises transpose products, submatrix offsets, negative strides, and writes through aliased storage. */
    fun run(expectSimd: Boolean = false) {
        check((KoblasEngine.simd != null) == expectSimd)
        if (!expectSimd) {
            check(koblas.providers.none { it.vendor != null })
            check(Vendor.entries.firstNotNullOfOrNull { KoblasEngine.exactVendor(it) } == null)
        }
        val portable = KoblasEngine.scalar
        check(portable.vendor == null)
        check(portable.name == "scalar")
        for (engine in listOf(portable, koblas)) {
            for ((rows, cols) in listOf(12 to 24, 24 to 48, 48 to 48)) {
                val a = DoubleArray(rows * cols) { (it % 19 - 9) / 17.0 }
                val x = DoubleArray(cols) { (it % 7 - 3) / 9.0 }
                val y = DoubleArray(rows)
                val expectedY = referenceGemv(rows, cols, a, x)
                val transposed = DoubleArray(cols)
                val expectedTransposed = referenceGemv(rows, cols, a, expectedY, transpose = true)
                val gram = DoubleArray(cols * cols)
                val expectedGram = referenceProduct(rows, cols, a, rows, cols, a, transposeA = true)
                repeat(8) {
                    engine.gemv(rows, cols, 1.0, a, x, 0.0, y)
                    engine.gemv(rows, cols, 1.0, a, y, 0.0, transposed, transpose = true)
                    engine.gemm(cols, cols, rows, 1.0, a, true, a, false, 0.0, gram)
                    assertAgreesWithReference(expectedY, y)
                    assertAgreesWithReference(expectedTransposed, transposed)
                    assertAgreesWithReference(expectedGram, gram)
                }
            }
            val matrix = doubleArrayOf(2.0, 3.0, 5.0, 7.0)
            val storage = doubleArrayOf(2.0, 3.0)
            val expected = referenceGemv(2, 2, matrix, storage.copyOf())
            engine.gemv(2, 2, 1.0, matrix, storage, 0.0, storage)
            assertAgreesWithReference(expected, storage)

            val identity = doubleArrayOf(1.0, 0.0, 0.0, 1.0)
            val parent = DoubleArray(36) { -99.0 }
            val expectedProduct = referenceProduct(2, 2, matrix, 2, 2, identity)
            engine.gemm(2, 2, 2, 1.0, matrix, false, identity, false, 0.0, parent, cOffset = 2 + 3 * 6, ldc = 6)
            for (j in 0 until 6) for (i in 0 until 6) {
                val expectedEntry = if (i in 2..3 && j in 3..4) expectedProduct[(i - 2) + (j - 3) * 2] else -99.0
                assertAgreesWithReference(doubleArrayOf(expectedEntry), doubleArrayOf(parent[i + j * 6]))
            }
            val reversed = doubleArrayOf(3.0, 0.0, 2.0)
            val output = DoubleArray(5) { -99.0 }
            engine.gemv(2, 2, 1.0, matrix, reversed, 0.0, output, xOffset = 2, xStride = -2, yOffset = 3, yStride = -2)
            val expectedStrided = referenceGemv(2, 2, matrix, doubleArrayOf(2.0, 3.0))
            assertAgreesWithReference(doubleArrayOf(-99.0, expectedStrided[1], -99.0, expectedStrided[0], -99.0), output)
        }
        if (expectSimd) {
            Vendor.entries.firstNotNullOfOrNull { KoblasEngine.exactVendor(it) }?.let { host ->
                val actual = DoubleArray(4)
                val matrix = doubleArrayOf(2.0, 3.0, 5.0, 7.0)
                val expectedProduct = referenceProduct(2, 2, matrix, 2, 2, matrix)
                host.gemm(2, 2, 2, 1.0, matrix, false, matrix, false, 0.0, actual)
                assertAgreesWithReference(expectedProduct, actual)
                println("Published FFM binding: ${host.vendor}")
            }
        }
    }

    private fun referenceGemv(rows: Int, cols: Int, a: DoubleArray, x: DoubleArray, transpose: Boolean = false): DoubleArray {
        val outRows = if (transpose) cols else rows
        val depth = if (transpose) rows else cols
        return DoubleArray(outRows) { row ->
            var sum = 0.0
            for (k in 0 until depth) sum += (if (transpose) a[k + row * rows] else a[row + k * rows]) * x[k]
            sum
        }
    }

    private fun referenceProduct(
        aRows: Int,
        aCols: Int,
        a: DoubleArray,
        bRows: Int,
        bCols: Int,
        b: DoubleArray,
        transposeA: Boolean = false,
    ): DoubleArray {
        val rows = if (transposeA) aCols else aRows
        val depth = if (transposeA) aRows else aCols
        check(depth == bRows)
        return DoubleArray(rows * bCols) { index ->
            val row = index % rows
            val column = index / rows
            var sum = 0.0
            for (k in 0 until depth) {
                sum += (if (transposeA) a[k + row * aRows] else a[row + k * aRows]) * b[k + column * bRows]
            }
            sum
        }
    }

    private fun assertAgreesWithReference(expected: DoubleArray, actual: DoubleArray) {
        check(expected.size == actual.size)
        for (i in expected.indices) {
            check(abs(expected[i] - actual[i]) <= 1e-11 * (1.0 + abs(expected[i]))) {
                "Entry $i: expected ${expected[i]}, got ${actual[i]}"
            }
        }
    }
}
