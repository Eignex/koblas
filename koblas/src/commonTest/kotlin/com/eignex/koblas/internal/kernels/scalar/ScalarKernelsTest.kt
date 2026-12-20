package com.eignex.koblas.internal.kernels.scalar

import com.eignex.koblas.*
import com.eignex.koblas.dense.ReferenceBlas
import com.eignex.koblas.internal.engine.EngineImplementation.*
import com.eignex.koblas.internal.kernels.*
import kotlin.random.Random
import kotlin.test.Test

class ScalarKernelsTest {
    @Test
    fun `whole level three callbacks agree with the reference on addressed outputs`() {
        val rng = Random(20261103)
        val a = wellConditioned(4, rng)
        val b = randomMatrix(4, 4, rng)
        val poison = DenseMatrix.wrap(4, 4, DoubleArray(16) { Double.NaN })
        for (operation in listOf(Gemm, Gemmt, Symm, Syrk, Syr2k, Trmm, Trsm)) {
            // Each operation varies only the flags it reads: a general product has no triangle, a symmetric
            // product no transpose, and only the symmetric and triangular products have a side.
            val lowers = if (operation == Gemm) listOf(false) else listOf(false, true)
            val transposes = if (operation == Symm) listOf(false) else listOf(false, true)
            val rights = if (operation in listOf(Symm, Trmm, Trsm)) listOf(false, true) else listOf(false)
            for (lower in lowers) {
                for (transpose in transposes) {
                    for (right in rights) {
                        for (alpha in listOf(0.0, 0.75)) {
                            val expected = randomMatrix(6, 6, rng)
                            val actual = expected.copyOf()
                            val e = expected.view(1, 1, 4, 4)
                            val c = actual.view(1, 1, 4, 4)
                            val input = if (alpha == 0.0) poison else a
                            when (operation) {
                                Gemm -> {
                                    ReferenceBlas.gemm(alpha, a, transpose, b, !transpose, -0.5, e)
                                    KoblasEngine.scalar.gemm(alpha, input, transpose, b, !transpose, -0.5, c)
                                }

                                Gemmt -> {
                                    ReferenceBlas.gemmt(alpha, a, transpose, b, !transpose, -0.5, e, lower)
                                    KoblasEngine.scalar.gemmt(
                                        alpha,
                                        input,
                                        transpose,
                                        b,
                                        !transpose,
                                        -0.5,
                                        c,
                                        lower,
                                    )
                                }

                                Symm -> {
                                    ReferenceBlas.symm(alpha, a, b, -0.5, e, lower, right)
                                    KoblasEngine.scalar.symm(alpha, input, b, -0.5, c, lower, right)
                                }

                                Syrk -> {
                                    ReferenceBlas.syrk(alpha, a, transpose, -0.5, e, lower)
                                    KoblasEngine.scalar.syrk(alpha, input, transpose, -0.5, c, lower)
                                }

                                Syr2k -> {
                                    ReferenceBlas.syr2k(alpha, a, b, transpose, -0.5, e, lower)
                                    KoblasEngine.scalar.syr2k(alpha, input, b, transpose, -0.5, c, lower)
                                }

                                Trmm -> {
                                    ReferenceBlas.trmm(a, e, lower, transpose, right = right, alpha = alpha)
                                    KoblasEngine.scalar.trmm(input, c, lower, transpose, right = right, alpha = alpha)
                                }

                                Trsm -> {
                                    ReferenceBlas.trsm(a, e, lower, transpose, right = right, alpha = alpha)
                                    KoblasEngine.scalar.trsm(input, c, lower, transpose, right = right, alpha = alpha)
                                }

                                else -> error("Unexpected operation $operation")
                            }
                            assertCallbacksAgreeWithReference(
                                expected.values,
                                actual.values,
                                "$operation $lower $transpose $right $alpha",
                            )
                        }
                    }
                }
            }
        }
    }

    @Test
    fun `whole level two callbacks agree with the reference`() {
        val rng = Random(20261104)
        val a = wellConditioned(4, rng)
        val x = DenseVector.wrap(randomVector(4, rng))
        val y = DenseVector.wrap(randomVector(4, rng))
        for (lower in listOf(false, true)) {
            for (transpose in listOf(false, true)) {
                for (operation in listOf(Gemv, Symv, Trsv, Trmv)) {
                    val expected = y.toDoubleArray()
                    val actual = DenseVector.wrap(expected.copyOf())
                    when (operation) {
                        Gemv -> {
                            ReferenceBlas.gemv(0.75, a, x.values, -0.5, expected, transpose)
                            KoblasEngine.scalar.gemv(0.75, a, x, -0.5, actual, transpose = transpose)
                        }

                        Symv -> {
                            ReferenceBlas.symv(0.75, a, x.values, -0.5, expected, lower)
                            KoblasEngine.scalar.symv(0.75, a, x, -0.5, actual, lower = lower)
                        }

                        Trsv -> {
                            ReferenceBlas.trsv(a, expected, lower, transpose)
                            KoblasEngine.scalar.trsv(a, actual, lower = lower, transpose = transpose)
                        }

                        Trmv -> {
                            ReferenceBlas.trmv(a, expected, lower, transpose)
                            KoblasEngine.scalar.trmv(a, actual, lower = lower, transpose = transpose)
                        }

                        else -> error("Unexpected operation $operation")
                    }
                    assertCallbacksAgreeWithReference(expected, actual.values, "$operation $lower $transpose")
                }
            }
            for (operation in listOf(Ger, Syr, Syr2)) {
                val expected = a.copyOf()
                val actual = a.copyOf()
                when (operation) {
                    Ger -> {
                        ReferenceBlas.ger(0.75, x.values, y.values, expected)
                        KoblasEngine.scalar.ger(0.75, x, y, actual)
                    }

                    Syr -> {
                        ReferenceBlas.syr(0.75, x, expected, lower)
                        KoblasEngine.scalar.syr(0.75, x, actual, lower = lower)
                    }

                    Syr2 -> {
                        ReferenceBlas.syr2(0.75, x, y, expected, lower)
                        KoblasEngine.scalar.syr2(0.75, x, y, actual, lower = lower)
                    }

                    else -> error("Unexpected operation $operation")
                }
                assertCallbacksAgreeWithReference(expected.values, actual.values, "$operation $lower")
            }
        }
    }

    private fun assertCallbacksAgreeWithReference(expected: DoubleArray, actual: DoubleArray, context: String) =
        assertClose(expected, actual, context)
}
