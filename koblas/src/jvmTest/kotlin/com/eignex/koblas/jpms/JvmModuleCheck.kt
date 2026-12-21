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
        val expectedY = DoubleArray(n)
        val actualY = DoubleArray(n)
        portable.gemv(n, n, 1.0, dense, vector, 0.0, expectedY)
        koblas.gemv(n, n, 1.0, dense, vector, 0.0, actualY)
        assertClose(expectedY, actualY)

        val expectedGram = DoubleArray(n * n)
        val actualGram = DoubleArray(n * n)
        portable.gemm(n, n, n, 1.0, dense, true, dense, false, 0.0, expectedGram)
        koblas.gemm(n, n, n, 1.0, dense, true, dense, false, 0.0, actualGram)
        assertClose(expectedGram, actualGram)

        for (engine in listOf(portable, koblas)) {
            val a = doubleArrayOf(2.0, 3.0, 5.0, 7.0)
            val x = doubleArrayOf(2.0, 3.0)
            val y = DoubleArray(2)
            engine.gemv(2, 2, 1.0, a, x, 0.0, y)
            assertClose(doubleArrayOf(19.0, 27.0), y)

            val identity = doubleArrayOf(1.0, 0.0, 0.0, 1.0)
            val parent = DoubleArray(36) { -99.0 }
            engine.gemm(2, 2, 2, 1.0, a, false, identity, false, 0.0, parent, cOffset = 2 + 3 * 6, ldc = 6)
            for (j in 0 until 6) {
                for (i in 0 until 6) {
                    val expected = if (i in 2..3 && j in 3..4) a[(i - 2) + (j - 3) * 2] else -99.0
                    assertClose(doubleArrayOf(expected), doubleArrayOf(parent[i + j * 6]))
                }
            }
            val reversed = doubleArrayOf(3.0, 0.0, 2.0)
            val output = DoubleArray(5) { -99.0 }
            engine.gemv(2, 2, 1.0, a, reversed, 0.0, output, xOffset = 2, xStride = -2, yOffset = 3, yStride = -2)
            assertClose(doubleArrayOf(-99.0, 27.0, -99.0, 19.0, -99.0), output)
        }
        if (expectSimd) {
            Vendor.entries.firstNotNullOfOrNull { KoblasEngine.vendor(it) }?.let { host ->
                val a = doubleArrayOf(2.0, 3.0, 5.0, 7.0)
                val product = DoubleArray(4)
                host.gemm(2, 2, 2, 1.0, a, false, a, false, 0.0, product)
                assertClose(doubleArrayOf(19.0, 27.0, 45.0, 64.0), product)
                println("JPMS FFM binding: ${host.vendor}")
            }
        }
    }

    private fun assertClose(expected: DoubleArray, actual: DoubleArray) {
        check(expected.size == actual.size)
        for (i in expected.indices) {
            check(abs(expected[i] - actual[i]) <= 1e-11 * (1.0 + abs(expected[i]))) {
                "Entry $i: expected ${expected[i]}, got ${actual[i]}"
            }
        }
    }
}
