package com.eignex.koblas.dense

import com.eignex.koblas.*
import com.eignex.koblas.internal.engine.*
import com.eignex.koblas.internal.jvm25.simd.*
import com.eignex.koblas.internal.kernels.*
import com.eignex.koblas.internal.kernels.scalar.ScalarPanelKernels
import com.eignex.koblas.internal.kernels.scalar.ScalarTriangularKernels
import kotlin.random.Random
import kotlin.test.assertEquals

// Each vector width and FMA setting requires a fresh JVM.
internal object SimdRuntimePathCheck {
    @JvmStatic
    fun main(args: Array<String>) {
        val lanes = SIMD_SPECIES.length()
        println("preferred lanes=$lanes hardware fma=$hardwareFusedMultiplyAdd")
        assertHardwareFmaAgreesWithVm()
        val expectedLanes = args.getOrNull(0)?.toIntOrNull()
        if (expectedLanes != null) {
            check(lanes == expectedLanes) { "this process resolved $lanes lanes, expected $expectedLanes" }
        }
        val expectedFma = args.getOrNull(1)?.toBooleanStrictOrNull()
        if (expectedFma != null) {
            check(hardwareFusedMultiplyAdd == expectedFma) {
                "this process reports fma=$hardwareFusedMultiplyAdd, expected $expectedFma"
            }
        }
        val engine = requireNotNull(KoblasEngine.simd) { "no Vector API arm" }
        assertReductionsAgreeWithReference(engine)
        SimdVectorOpsTest().`dot agrees with the scalar oracle across independent offsets and vector boundaries`()
        assertIamaxHonoursItsContract(engine)
        SimdVectorKernelsTest().`index search identifies the first vectorized length`()
        SimdVectorOpsTest().`iamax agrees with the scalar oracle when blocks keep improving`()
        SimdVectorOpsTest().`iamax distinguishes magnitudes sharing a high word`()
        val panels = engine.panelProvider
        check(
            panels.name == "simd-panel($lanes lanes)",
        ) { "the backend named ${panels.name} at $lanes lanes" }

        assertPanelKernelsAgreeWithReference(panels)
        assertPanelContractHolds(panels)
        assertEmptyExtentsReadNothing(panels)
        assertPanelsStayInsideTheirWindows(panels)
        assertExecutionGroupIsUsable(panels)

        check(panels.implementationFor(PanelWork.MultiDot, lanes, 4) == panels.name) {
            "a panel of one whole lane block did not reach the vector body at $lanes lanes"
        }
        check(panels.implementationFor(PanelWork.RankUpdate, lanes - 1, 4) == ScalarPanelKernels.name) {
            "a rank update shorter than a lane block reached the vector body at $lanes lanes"
        }
        check(panels.implementationFor(PanelWork.MultiDot, lanes - 1, 4) == panels.name) {
            "a reduction shorter than a lane block missed its short body at $lanes lanes"
        }
        checkProducts(engine, lanes)
        val triangles = engine.triangularProvider
        check(triangles.name == "simd-substitution($lanes lanes)") {
            "the backend named ${triangles.name} at $lanes lanes"
        }
        assertTriangularKernelsAgreeWithReference(triangles, lanes)
        assertSingleSideAgreesWithReference(triangles, lanes)
        println("panel, tile and substitution conformance passed at $lanes lanes with fma=$hardwareFusedMultiplyAdd")
    }

    private fun checkProducts(engine: KoblasEngine, lanes: Int) {
        val products = engine.productProvider
        check(products.tileRows % lanes == 0) {
            "the product tile has ${products.tileRows} rows, which is not lane blocks at $lanes lanes"
        }
        assertProductBlockAgreesWithReference(products)
        assertEmptyProductBlockReadsNothing(products)
        assertZeroBetaOverwritesPoison(products)
        assertDepthBlocksAccumulate(products)
        for ((m, n, k) in listOf(
            Triple(products.tileRows * 4, products.tileColumns * 4, 64),
            Triple(products.tileRows * 4 + 1, products.tileColumns * 4 + 1, 64),
            Triple(37, 29, 41),
        )) {
            println("gemm ${m}x${n}x$k at $lanes lanes: ${products.implementationsFor(m, n, k)}")
        }
    }

    // At least two steps are needed to exercise multiply-add and multiply-subtract.
    private fun assertTriangularKernelsAgreeWithReference(kernels: TriangularKernels, lanes: Int) {
        val rng = Random(20261013)
        val order = 3
        val n = order + 2
        val start = 1
        val xOffset = 3
        // Five lane blocks plus a tail exercise the four-block, single-block and scalar paths together.
        for (sides in intArrayOf(lanes - 1, lanes, lanes + 1, 4 * lanes, 5 * lanes + 1)) {
            for (rhsStride in intArrayOf(1, 2)) {
                val orderStride = sides * rhsStride + 2
                val bodies = when {
                    rhsStride != 1 || sides < lanes -> listOf(ScalarTriangularKernels.name)
                    sides % lanes == 0 -> listOf(kernels.name)
                    else -> listOf(kernels.name, ScalarTriangularKernels.name)
                }
                assertEquals(
                    bodies,
                    kernels.implementationsFor(order, sides, if (sides == 1) orderStride == 1 else rhsStride == 1),
                    "diagonal block order=$order sides=$sides rhsStride=$rhsStride",
                )
                for (lower in booleanArrayOf(false, true)) {
                    for (transposed in booleanArrayOf(false, true)) {
                        for (unitDiag in booleanArrayOf(false, true)) {
                            val (triangle, _) = poisonedTriangle(rng, n, lower != transposed, unitDiag)
                            val initial = DoubleArray(xOffset + order * orderStride + 4) { -17.0 }
                            for (p in 0 until order) {
                                for (r in 0 until sides) {
                                    initial[xOffset + p * orderStride + r * rhsStride] = rng.nextDouble(-1.0, 1.0)
                                }
                            }
                            for (solve in booleanArrayOf(false, true)) {
                                val expected = initial.copyOf()
                                val actual = initial.copyOf()
                                for ((backend, x) in listOf(ScalarTriangularKernels to expected, kernels to actual)) {
                                    backend.diagonal(
                                        solve, triangle.values, n, start, order, transposed, lower, unitDiag,
                                        x, xOffset, orderStride, rhsStride, sides,
                                    )
                                }

                                assertClose(
                                    expected,
                                    actual,
                                    "diagonal solve=$solve lower=$lower transposed=$transposed unit=$unitDiag " +
                                        "sides=$sides rhsStride=$rhsStride bodies=$bodies",
                                )
                            }
                        }
                    }
                }
            }
        }
    }

    private fun assertSingleSideAgreesWithReference(kernels: TriangularKernels, lanes: Int) {
        val rng = Random(20261031)
        for (order in intArrayOf(lanes + 1, 4 * lanes + 3)) {
            val n = order + 2
            val start = 1
            check(
                kernels.implementationsFor(order, 1, contiguous = true) ==
                    listOf(kernels.name),
            ) {
                "a single contiguous side of order $order missed its body at $lanes lanes"
            }
            for (lower in booleanArrayOf(false, true)) {
                for (transposed in booleanArrayOf(false, true)) {
                    for (unitDiag in booleanArrayOf(false, true)) {
                        val (triangle, _) = poisonedTriangle(rng, n, lower != transposed, unitDiag)
                        val values = DoubleArray(order) { rng.nextDouble(-1.0, 1.0) }
                        for (solve in booleanArrayOf(false, true)) {
                            val paired = DoubleArray(2 * order) { if (it % 2 == 0) values[it / 2] else 0.0 }
                            val actual = values.copyOf()
                            ScalarTriangularKernels.diagonal(
                                solve, triangle.values, n, start, order, transposed, lower, unitDiag,
                                paired, 0, 2, 1, 2,
                            )
                            kernels.diagonal(
                                solve, triangle.values, n, start, order, transposed, lower, unitDiag,
                                actual, 0, 1, 1, 1,
                            )

                            assertClose(
                                DoubleArray(order) { paired[2 * it] },
                                actual,
                                "single side order=$order solve=$solve lower=$lower transposed=$transposed " +
                                    "unit=$unitDiag",
                            )
                        }
                    }
                }
            }
        }
    }
}
