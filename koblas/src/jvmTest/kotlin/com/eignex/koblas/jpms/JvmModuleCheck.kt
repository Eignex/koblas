package com.eignex.koblas.jpms

import com.eignex.koblas.KoblasEngine
import com.eignex.koblas.Vendor
import com.eignex.koblas.koblas
import kotlin.math.abs

/** Verifies the packaged JVM artifact when loaded on the JPMS module path. */
internal object JvmModuleCheck {
    @JvmStatic
    fun main(args: Array<String>) {
        val expectSimd = args.single().toBooleanStrict()
        val module = KoblasEngine::class.java.module
        check(module.isNamed && module.name == "com.eignex.koblas") {
            "Expected named module com.eignex.koblas, got ${module.name}"
        }
        check((KoblasEngine.simd != null) == expectSimd) {
            "Expected simd=$expectSimd, got ${KoblasEngine.simd}"
        }
        if (!expectSimd) {
            check(koblas.vendor == null)
            check(Vendor.entries.firstNotNullOfOrNull { KoblasEngine.vendor(it) } == null)
        }
        val portable = KoblasEngine.scalar
        check(portable.vendor == null && portable.name == "scalar")

        val n = 48
        val dense = DoubleArray(n * n) { (it % 19 - 9) / 17.0 }
        val vector = DoubleArray(n) { (it % 7 - 3) / 9.0 }
        val expectedDenseY = referenceGemv(n, n, dense, vector)
        val expectedDenseGram = referenceProduct(n, n, dense, n, n, dense, transposeA = true)

        val matrix = doubleArrayOf(2.0, 3.0, 5.0, 7.0)
        val input = doubleArrayOf(2.0, 3.0)
        val identity = doubleArrayOf(1.0, 0.0, 0.0, 1.0)
        val expectedSmallY = referenceGemv(2, 2, matrix, input)
        val expectedPadded = referenceProduct(2, 2, matrix, 2, 2, identity)

        for (engine in listOf(portable, koblas)) {
            val actualDenseY = DoubleArray(n)
            engine.gemv(n, n, 1.0, dense, vector, 0.0, actualDenseY)
            assertAgreesWithReference(expectedDenseY, actualDenseY)

            val actualDenseGram = DoubleArray(n * n)
            engine.gemm(n, n, n, 1.0, dense, true, dense, false, 0.0, actualDenseGram)
            assertAgreesWithReference(expectedDenseGram, actualDenseGram)

            val actualSmallY = DoubleArray(2)
            engine.gemv(2, 2, 1.0, matrix, input, 0.0, actualSmallY)
            assertAgreesWithReference(expectedSmallY, actualSmallY)

            val parent = DoubleArray(36) { -99.0 }
            engine.gemm(2, 2, 2, 1.0, matrix, false, identity, false, 0.0, parent, cOffset = 2 + 3 * 6, ldc = 6)
            for (j in 0 until 6) {
                for (i in 0 until 6) {
                    val expectedEntry = if (i in 2..3 && j in 3..4) expectedPadded[(i - 2) + (j - 3) * 2] else -99.0
                    assertAgreesWithReference(doubleArrayOf(expectedEntry), doubleArrayOf(parent[i + j * 6]))
                }
            }

            val reversed = doubleArrayOf(3.0, 0.0, 2.0)
            val output = DoubleArray(5) { -99.0 }
            engine.gemv(2, 2, 1.0, matrix, reversed, 0.0, output, xOffset = 2, xStride = -2, yOffset = 3, yStride = -2)
            assertAgreesWithReference(
                doubleArrayOf(-99.0, expectedSmallY[1], -99.0, expectedSmallY[0], -99.0),
                output,
            )
        }
        if (expectSimd) {
            Vendor.entries.firstNotNullOfOrNull { KoblasEngine.vendor(it) }?.let { host ->
                val expectedProduct = referenceProduct(2, 2, matrix, 2, 2, matrix)
                val product = DoubleArray(4)
                host.gemm(2, 2, 2, 1.0, matrix, false, matrix, false, 0.0, product)
                assertAgreesWithReference(expectedProduct, product)
                println("JPMS FFM binding: ${host.vendor}")
            }
        }
    }

    private fun referenceGemv(rows: Int, cols: Int, a: DoubleArray, x: DoubleArray): DoubleArray =
        DoubleArray(rows) { row ->
            var sum = 0.0
            for (k in 0 until cols) sum += a[row + k * rows] * x[k]
            sum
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
