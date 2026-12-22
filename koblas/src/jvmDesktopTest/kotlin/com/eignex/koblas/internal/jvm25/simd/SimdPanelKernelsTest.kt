package com.eignex.koblas.internal.jvm25.simd

import com.eignex.koblas.*
import com.eignex.koblas.dense.assertLargeColumnUpdatesAgreeWithReference
import com.eignex.koblas.internal.engine.*
import com.eignex.koblas.internal.kernels.*
import com.eignex.koblas.internal.kernels.scalar.ScalarPanelKernels
import com.eignex.koblas.koblas
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

// Use the engine to avoid linking the SIMD object when the Vector API module is absent.
class SimdPanelKernelsTest {
    private val kernels: PanelKernels? = KoblasEngine.simd?.panelProvider

    @Test
    fun `long column updates agree with the scalar oracle`() {
        val kernels = kernels ?: return skipped()

        assertLargeColumnUpdatesAgreeWithReference(kernels)
    }

    @Test
    fun `a panel with lanes to fill reaches the vector body and a shorter one does not`() {
        val kernels = kernels ?: return skipped()
        val lanes = lanes()

        for (work in vectorised()) {
            assertEquals(kernels.name, kernels.implementationFor(work, lanes, 4), "$work at $lanes rows")
            assertEquals(
                if (hasShortBody(work)) kernels.name else ScalarPanelKernels.name,
                kernels.implementationFor(work, lanes - 1, 4),
                "$work at ${lanes - 1} rows",
            )
        }
    }

    @Test
    fun `a short reduction or update runs a body of its own and is handed over whole`() {
        val kernels = kernels ?: return skipped()

        for (work in listOf(PanelWork.MultiDot, PanelWork.ColumnUpdate)) {
            for (rows in 1 until lanes()) {
                assertEquals(kernels.name, kernels.implementationFor(work, rows, 4096), "$work over $rows rows")
                assertEquals(
                    4096,
                    kernels.executionGroup(work, rows, 4096),
                    "$work over $rows rows is handed over whole",
                )
            }
        }
    }

    @Test
    fun `a single row update ignores the destination stride`() {
        val kernels = kernels ?: return skipped()
        if (lanes() == 1) return

        val body = kernels.implementationFor(PanelWork.ColumnUpdate, 1, 4, contiguous = false)

        assertEquals(kernels.name, body)
    }

    @Test
    fun `a wide strided shared vector is portable work`() {
        val kernels = kernels ?: return skipped()

        for (work in vectorised()) {
            assertEquals(
                ScalarPanelKernels.name,
                kernels.implementationFor(work, WIDE, 4, contiguous = false),
                "$work strided",
            )
        }
    }

    @Test
    fun `a contiguous reduction panel is handed every column at once`() {
        val kernels = kernels ?: return skipped()

        val group = kernels.executionGroup(PanelWork.MultiDot, WIDE, 64)

        assertEquals(64, group)
    }

    @Test
    fun `the vector body agrees with the portable one to within one rounding of each term`() {
        val kernels = kernels ?: return skipped()
        val rows = 1000
        val a = DoubleArray(rows) { 1.0 / (it + 1) }
        val x = DoubleArray(rows) { 1.0 / (it + 3) }

        val vector = DoubleArray(1)
        kernels.multiDot(1.0, a, 0, rows, x, 0, 1, rows, 1, 0.0, vector, 0, 1)
        val portable = DoubleArray(1)
        ScalarPanelKernels.multiDot(1.0, a, 0, rows, x, 0, 1, rows, 1, 0.0, portable, 0, 1)

        val bound = rows * 2.220446049250313e-16 * portable[0]
        assertTrue(
            abs(vector[0] - portable[0]) <= bound,
            "fma=$hardwareFusedMultiplyAdd vector ${vector[0]} portable ${portable[0]}",
        )
    }

    private fun hasShortBody(work: PanelWork): Boolean = work == PanelWork.MultiDot || work == PanelWork.ColumnUpdate

    private fun lanes(): Int = requireNotNull(KoblasEngine.simd?.roles).vectors.minimumLength(EngineImplementation.Dot)

    private fun vectorised() = PanelWork.entries

    private fun skipped() {
        println("SKIPPED: no Vector API module on this runtime; the panel bodies were not exercised")
    }

    private companion object {
        const val WIDE = 512
    }
}
