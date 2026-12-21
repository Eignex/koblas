package com.eignex.koblas.internal.scheduling

import com.eignex.koblas.*
import com.eignex.koblas.dense.*
import com.eignex.koblas.internal.kernels.*
import com.eignex.koblas.internal.storage.BufferPool
import com.eignex.koblas.internal.storage.MAX_IDLE_LENGTHS
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class TriangularSchedulingTest {
    private val rng = Random(20261103)

    @Test
    fun `trsm solves every flag combination inside and across diagonal blocks`() = withEngines { blas ->
        forEachCase(triangularShapes()) { order, sides, flags -> assertSolves(blas, order, sides, flags) }
    }

    @Test
    fun `trmm multiplies every flag combination inside and across diagonal blocks`() = withEngines { blas ->
        forEachCase(triangularShapes()) { order, sides, flags -> assertMultiplies(blas, order, sides, flags) }
    }

    // The smaller cases cover every flag combination, so alternate diagonal modes for the larger shapes.
    @Test
    fun `trsm agrees with the oracle over three diagonal blocks`() = withEngines { blas ->
        forEachThreeBlockCase { order, sides, flags -> assertSolves(blas, order, sides, flags) }
    }

    @Test
    fun `trmm agrees with the oracle over three diagonal blocks`() = withEngines { blas ->
        forEachThreeBlockCase { order, sides, flags -> assertMultiplies(blas, order, sides, flags) }
    }

    private fun assertSolves(blas: KoblasEngine, order: Int, sides: Int, flags: Flags) {
        val (triangle, _) = poisonedTriangle(rng, order, flags.lower, flags.unitDiag)
        // Keep large unit-diagonal systems well conditioned to limit error in the generated right-hand sides.
        if (order > 2 * TRIANGULAR_DIAGONAL_BLOCK) {
            for (column in 0 until order) {
                for (row in 0 until order) {
                    if (row != column) triangle[row, column] /= order
                }
            }
        }
        val solution = randomMatrix(if (flags.right) sides else order, if (flags.right) order else sides, rng)
        val b = solution.copyOf()
        ReferenceBlas.trmm(triangle, b, flags.lower, flags.transpose, flags.unitDiag, flags.right, 1.0 / ALPHA)

        blas.trsm(triangle, b, flags.lower, flags.transpose, flags.unitDiag, flags.right, ALPHA)

        assertClose(solution.values, b.values, "trsm order=$order sides=$sides $flags", SOLVE_TOLERANCE)
    }

    private fun assertMultiplies(blas: KoblasEngine, order: Int, sides: Int, flags: Flags) {
        val (triangle, _) = poisonedTriangle(rng, order, flags.lower, flags.unitDiag)
        val start = randomMatrix(if (flags.right) sides else order, if (flags.right) order else sides, rng)
        val expected = start.copyOf()
        ReferenceBlas.trmm(triangle, expected, flags.lower, flags.transpose, flags.unitDiag, flags.right, ALPHA)
        val actual = start.copyOf()

        blas.trmm(triangle, actual, flags.lower, flags.transpose, flags.unitDiag, flags.right, ALPHA)

        assertClose(expected.values, actual.values, "trmm order=$order sides=$sides $flags", TOLERANCE)
    }

    @Test
    fun `a zero alpha fills the block without reading the triangle`() = withEngines { blas ->
        val order = TRIANGULAR_DIAGONAL_BLOCK + 3
        val sides = 5
        val triangle = DenseMatrix.wrap(order, order, DoubleArray(order * order) { Double.NaN })
        for (solve in booleanArrayOf(false, true)) {
            val b = randomMatrix(order, sides, rng)

            if (solve) {
                blas.trsm(triangle, b, lower = true, alpha = 0.0)
            } else {
                blas.trmm(triangle, b, lower = true, alpha = 0.0)
            }

            assertTrue(b.values.all { it == 0.0 }, "a zero alpha left something behind, solve=$solve")
        }
    }

    @Test
    fun `a long thin triangular call retains bounded scratch`() = withEngines { blas ->
        val order = (MAX_IDLE_LENGTHS + 2) * TRIANGULAR_DIAGONAL_BLOCK
        val triangle = DenseMatrix.wrap(order, order, DoubleArray(order * order) { (it % 7 - 3) / (8.0 * order) })
        for (i in 0 until order) triangle[i, i] = 3.0 + i % 2
        for (solve in booleanArrayOf(false, true)) {
            val workspace = BufferPool()
            val b = DenseMatrix.wrap(order, 1, DoubleArray(order) { (it % 5 - 2) / 4.0 })
            val call = {
                requireNotNull(blas.roles).scheduleTriangularMatrix(
                    1.0, triangle.values, 0, order, order, lower = true, unitDiag = false, transpose = false,
                    b.values, 0, order, order, 1, right = false, solve = solve, arrays = workspace,
                )
            }

            call()
            val afterOne = workspace.idleLengths()
            repeat(3) { call() }

            val context = "${blas.name} order $order solve=$solve"
            assertTrue(afterOne > 0, "$context: the product updates did not retain their scratch")
            assertTrue(afterOne <= MAX_IDLE_LENGTHS, "$context left $afterOne lengths behind")
            assertEquals(afterOne, workspace.idleLengths(), "$context asked for a new length on a repeated call")
        }
    }

    @Test
    fun `triangular calls substitute diagonal blocks covering the order`() =
        withBackends { panels, products, triangles ->
            for (solve in booleanArrayOf(false, true)) {
                for (right in booleanArrayOf(false, true)) {
                    for (lower in booleanArrayOf(false, true)) {
                        for (transpose in booleanArrayOf(false, true)) {
                            val flags = Flags(lower, transpose, unitDiag = false, right = right)
                            assertTriangularBlocks(panels, products, triangles, flags, solve)
                        }
                    }
                }
            }
        }

    private fun assertTriangularBlocks(
        panels: PanelKernels,
        products: PackedProductKernels,
        triangles: TriangularKernels,
        flags: Flags,
        solve: Boolean,
    ) {
        val order = 2 * TRIANGULAR_DIAGONAL_BLOCK + 5
        val sides = 2 * VECTOR_SIDES + 1
        val recorded = RecordingTriangles(triangles)
        val blas = engineWithKernels(panels = panels, products = products, triangles = recorded)
        val (triangle, _) = poisonedTriangle(rng, order, flags.lower, unitDiag = false)
        val b = randomMatrix(if (flags.right) sides else order, if (flags.right) order else sides, rng)
        val op = if (solve) "trsm" else "trmm"
        val context = "$op order=$order sides=$sides $flags on ${triangles::class.simpleName}"

        if (solve) {
            blas.trsm(triangle, b, flags.lower, flags.transpose, right = flags.right, alpha = ALPHA)
        } else {
            blas.trmm(triangle, b, flags.lower, flags.transpose, right = flags.right, alpha = ALPHA)
        }

        val flip = flags.transpose != flags.right
        assertTrue(recorded.blocks.isNotEmpty(), "$context: no diagonal block was substituted")
        assertEquals(order, coveredOrder(recorded), "$context: the diagonal blocks did not cover the order")
        for (block in recorded.blocks) {
            assertEquals(flip, block.transposed, "$context: the substitution read the wrong corner")
            assertEquals(flags.lower != flip, block.lower, "$context: the substitution ran the wrong way")
            assertEquals(solve, block.solve, "$context: the wrong substitution ran")
        }
    }

    private fun coveredOrder(recorded: RecordingTriangles): Int {
        val covered = HashSet<Int>()
        for (block in recorded.blocks) for (step in block.start until block.start + block.size) covered.add(step)
        return covered.size
    }

    private data class Flags(val lower: Boolean, val transpose: Boolean, val unitDiag: Boolean, val right: Boolean)

    private inline fun forEachCase(shapes: List<Pair<Int, Int>>, body: (order: Int, sides: Int, flags: Flags) -> Unit) {
        for ((order, sides) in shapes) {
            for (right in booleanArrayOf(false, true)) {
                for (lower in booleanArrayOf(false, true)) {
                    for (transpose in booleanArrayOf(false, true)) {
                        for (unitDiag in booleanArrayOf(false, true)) {
                            body(order, sides, Flags(lower, transpose, unitDiag, right))
                        }
                    }
                }
            }
        }
    }

    private inline fun forEachThreeBlockCase(body: (order: Int, sides: Int, flags: Flags) -> Unit) {
        for (right in booleanArrayOf(false, true)) {
            for (lower in booleanArrayOf(false, true)) {
                for (transpose in booleanArrayOf(false, true)) {
                    val flags = Flags(lower, transpose, unitDiag = lower == transpose, right = right)
                    body(2 * TRIANGULAR_DIAGONAL_BLOCK + 5, VECTOR_SIDES + 1, flags)
                }
            }
        }
    }

    private fun triangularShapes(): List<Pair<Int, Int>> = listOf(
        1 to VECTOR_SIDES + 3,
        TRIANGULAR_DIAGONAL_BLOCK to 1,
        TRIANGULAR_DIAGONAL_BLOCK + 5 to 1,
    )

    private companion object {
        const val ALPHA = 0.875
        const val TOLERANCE = 1e-9

        const val SOLVE_TOLERANCE = 1e-7
    }
}
