@file:Suppress("LongParameterList")

package com.eignex.koblas.internal.jvm25.simd

import com.eignex.koblas.internal.kernels.*
import com.eignex.koblas.internal.kernels.scalar.ScalarPanelKernels
import com.eignex.koblas.internal.kernels.scalar.panelStore

internal object SimdPanelKernels : PanelKernels {
    override val id: String = "jvm-simd"

    private val SPECIES = SIMD_SPECIES

    private val LANE = SPECIES.length()

    /** Stored so scheduling decisions that compare it do not allocate. */
    override val name: String = "simd-panel($LANE lanes)"

    // Measurements did not establish a higher cutoff than one full vector.
    private val VECTOR_MINIMUM = MINIMUM_BLOCKS * LANE

    private fun vectorizes(rows: Int, contiguous: Boolean): Boolean = contiguous && rows >= VECTOR_MINIMUM

    // Wider rank groups enlarge the scalar corner of a triangular update.
    override fun executionGroup(work: PanelWork, rows: Int, columns: Int, contiguous: Boolean): Int {
        val preferred = when {
            contiguous && groupsWholeRow(work, rows) -> columns

            work == PanelWork.ColumnUpdate && contiguous -> COLUMN_UPDATE_GROUP

            work == PanelWork.RankUpdate -> if (LANE <= 2) WIDE_GROUP else NARROW_GROUP

            else -> WIDE_GROUP
        }
        return if (columns <= 0) 1 else minOf(preferred, columns)
    }

    override fun implementationFor(work: PanelWork, rows: Int, columns: Int, contiguous: Boolean): String =
        if (vectorizes(rows, contiguous) || reachesShortBody(work, rows, contiguous)) {
            name
        } else {
            ScalarPanelKernels.implementationFor(work, rows, columns, contiguous)
        }

    override fun gathersMultiDot(rows: Int): Boolean = vectorizes(rows, true) || isShort(rows)

    override fun multiDot(
        alpha: Double,
        a: DoubleArray,
        aOffset: Int,
        lda: Int,
        x: DoubleArray,
        xOffset: Int,
        xStride: Int,
        rows: Int,
        columns: Int,
        beta: Double,
        y: DoubleArray,
        yOffset: Int,
        yStride: Int,
    ) {
        if (reachesShortBody(PanelWork.MultiDot, rows, xStride == 1)) {
            multiDotShort(alpha, a, aOffset, lda, x, xOffset, rows, columns, beta, y, yOffset, yStride)
            return
        }
        if (!vectorizes(rows, xStride == 1)) {
            ScalarPanelKernels.multiDot(
                alpha, a, aOffset, lda, x, xOffset, xStride, rows, columns, beta, y, yOffset, yStride,
            )
            return
        }
        var c = 0
        while (c + MULTI_DOT_GROUP <= columns) {
            dotEight(alpha, a, aOffset + c * lda, lda, x, xOffset, rows, beta, y, yOffset + c * yStride, yStride)
            c += MULTI_DOT_GROUP
        }
        while (c + WIDE_GROUP <= columns) {
            dotFour(alpha, a, aOffset + c * lda, lda, x, xOffset, rows, beta, y, yOffset + c * yStride, yStride)
            c += WIDE_GROUP
        }
        while (c + NARROW_GROUP <= columns) {
            dotTwo(alpha, a, aOffset + c * lda, lda, x, xOffset, rows, beta, y, yOffset + c * yStride, yStride)
            c += NARROW_GROUP
        }
        while (c < columns) {
            panelStore(y, yOffset + c * yStride, alpha, SimdVectorOps.dot(a, aOffset + c * lda, x, xOffset, rows), beta)
            c++
        }
    }

    override fun columnUpdate(
        alpha: Double,
        a: DoubleArray,
        aOffset: Int,
        lda: Int,
        x: DoubleArray,
        xOffset: Int,
        xStride: Int,
        rows: Int,
        columns: Int,
        y: DoubleArray,
        yOffset: Int,
        yStride: Int,
    ) {
        if (rows <= 0 || columns <= 0) return
        if (reachesShortBody(PanelWork.ColumnUpdate, rows, yStride == 1)) {
            columnUpdateShort(alpha, a, aOffset, lda, x, xOffset, xStride, rows, columns, y, yOffset)
            return
        }
        if (isResident(rows) && yStride == 1) {
            columnUpdateResident(alpha, a, aOffset, lda, x, xOffset, xStride, rows, columns, y, yOffset)
            return
        }
        if (!vectorizes(rows, yStride == 1)) {
            ScalarPanelKernels.columnUpdate(
                alpha, a, aOffset, lda, x, xOffset, xStride, rows, columns, y, yOffset, yStride,
            )
            return
        }
        var c = 0
        while (c + COLUMN_UPDATE_GROUP <= columns) {
            updateEight(
                a, aOffset + c * lda, lda, rows, y, yOffset,
                alpha * x[xOffset + (c + 0) * xStride],
                alpha * x[xOffset + (c + 1) * xStride],
                alpha * x[xOffset + (c + 2) * xStride],
                alpha * x[xOffset + (c + 3) * xStride],
                alpha * x[xOffset + (c + 4) * xStride],
                alpha * x[xOffset + (c + 5) * xStride],
                alpha * x[xOffset + (c + 6) * xStride],
                alpha * x[xOffset + (c + 7) * xStride],
            )
            c += COLUMN_UPDATE_GROUP
        }
        while (c + WIDE_GROUP <= columns) {
            updateFour(
                a, aOffset + c * lda, lda, rows, y, yOffset,
                alpha * x[xOffset + c * xStride],
                alpha * x[xOffset + (c + 1) * xStride],
                alpha * x[xOffset + (c + 2) * xStride],
                alpha * x[xOffset + (c + 3) * xStride],
            )
            c += WIDE_GROUP
        }
        while (c + NARROW_GROUP <= columns) {
            updateTwo(
                a, aOffset + c * lda, lda, rows, y, yOffset,
                alpha * x[xOffset + c * xStride],
                alpha * x[xOffset + (c + 1) * xStride],
            )
            c += NARROW_GROUP
        }
        while (c < columns) {
            updateOne(a, aOffset + c * lda, rows, y, yOffset, alpha * x[xOffset + c * xStride])
            c++
        }
    }

    override fun coupledUpdateDot(
        alpha: Double,
        a: DoubleArray,
        aOffset: Int,
        lda: Int,
        x: DoubleArray,
        xOffset: Int,
        rows: Int,
        columns: Int,
        y: DoubleArray,
        yOffset: Int,
        coefficients: DoubleArray,
        coefficientOffset: Int,
        sums: DoubleArray,
        sumOffset: Int,
        xStride: Int,
        yStride: Int,
        coefficientStride: Int,
        sumStride: Int,
    ) {
        if (rows <= 0 || columns <= 0) return
        if (!vectorizes(rows, contiguous = xStride == 1 && yStride == 1 && coefficientStride == 1 && sumStride == 1)) {
            ScalarPanelKernels.coupledUpdateDot(
                alpha, a, aOffset, lda, x, xOffset, rows, columns, y, yOffset,
                coefficients, coefficientOffset, sums, sumOffset, xStride, yStride, coefficientStride, sumStride,
            )
            return
        }
        var c = 0
        while (c + WIDE_GROUP <= columns) {
            coupledFour(
                alpha, a, aOffset + c * lda, lda, x, xOffset, rows, y, yOffset,
                coefficients, coefficientOffset + c, sums, sumOffset + c,
            )
            c += WIDE_GROUP
        }
        while (c + NARROW_GROUP <= columns) {
            coupledTwo(
                alpha, a, aOffset + c * lda, lda, x, xOffset, rows, y, yOffset,
                coefficients, coefficientOffset + c, sums, sumOffset + c,
            )
            c += NARROW_GROUP
        }
        while (c < columns) {
            coupledOne(
                alpha, a, aOffset + c * lda, x, xOffset, rows, y, yOffset,
                coefficients[coefficientOffset + c], sums, sumOffset + c,
            )
            c++
        }
    }

    override fun rankUpdate(
        alpha: Double,
        a: DoubleArray,
        aOffset: Int,
        lda: Int,
        x: DoubleArray,
        xOffset: Int,
        xStride: Int,
        rows: Int,
        columns: Int,
        coefficients: DoubleArray,
        coefficientOffset: Int,
        coefficientStride: Int,
    ) {
        if (rows <= 0 || columns <= 0) return
        if (!vectorizes(rows, xStride == 1)) {
            ScalarPanelKernels.rankUpdate(
                alpha, a, aOffset, lda, x, xOffset, xStride, rows, columns,
                coefficients, coefficientOffset, coefficientStride,
            )
            return
        }
        var c = 0
        while (c + WIDE_GROUP <= columns) {
            rankFour(
                a, aOffset + c * lda, lda, x, xOffset, rows,
                alpha * coefficients[coefficientOffset + c * coefficientStride],
                alpha * coefficients[coefficientOffset + (c + 1) * coefficientStride],
                alpha * coefficients[coefficientOffset + (c + 2) * coefficientStride],
                alpha * coefficients[coefficientOffset + (c + 3) * coefficientStride],
            )
            c += WIDE_GROUP
        }
        while (c + NARROW_GROUP <= columns) {
            rankTwo(
                a, aOffset + c * lda, lda, x, xOffset, rows,
                alpha * coefficients[coefficientOffset + c * coefficientStride],
                alpha * coefficients[coefficientOffset + (c + 1) * coefficientStride],
            )
            c += NARROW_GROUP
        }
        while (c < columns) {
            updateOne(
                x,
                xOffset,
                rows,
                a,
                aOffset + c * lda,
                alpha * coefficients[coefficientOffset + c * coefficientStride],
            )
            c++
        }
    }

    override fun rankTwoUpdate(
        alpha: Double,
        a: DoubleArray,
        aOffset: Int,
        lda: Int,
        x: DoubleArray,
        xOffset: Int,
        xStride: Int,
        y: DoubleArray,
        yOffset: Int,
        yStride: Int,
        rows: Int,
        columns: Int,
        u: DoubleArray,
        uOffset: Int,
        uStride: Int,
        v: DoubleArray,
        vOffset: Int,
        vStride: Int,
    ) {
        if (rows <= 0 || columns <= 0) return
        if (!vectorizes(rows, xStride == 1 && yStride == 1)) {
            ScalarPanelKernels.rankTwoUpdate(
                alpha, a, aOffset, lda, x, xOffset, xStride, y, yOffset, yStride, rows, columns,
                u, uOffset, uStride, v, vOffset, vStride,
            )
            return
        }
        var c = 0
        while (c + NARROW_GROUP <= columns) {
            symmetricTwo(
                a, aOffset + c * lda, lda, x, xOffset, y, yOffset, rows,
                alpha * u[uOffset + c * uStride], alpha * v[vOffset + c * vStride],
                alpha * u[uOffset + (c + 1) * uStride], alpha * v[vOffset + (c + 1) * vStride],
            )
            c += NARROW_GROUP
        }
        if (c < columns) {
            symmetricOne(
                a, aOffset + c * lda, x, xOffset, y, yOffset, rows,
                alpha * u[uOffset + c * uStride], alpha * v[vOffset + c * vStride],
            )
        }
    }

    private fun isShort(rows: Int): Boolean = rows in 1 until VECTOR_MINIMUM

    // Multi-dot groups its own columns. For short updates, a call per group can cost more than the arithmetic.
    private fun groupsWholeRow(work: PanelWork, rows: Int): Boolean = work == PanelWork.MultiDot ||
        (work == PanelWork.ColumnUpdate && (isShort(rows) || isResident(rows)))

    private fun reachesShortBody(work: PanelWork, rows: Int, contiguous: Boolean): Boolean =
        isShort(rows) && when (work) {
            PanelWork.MultiDot -> contiguous
            PanelWork.ColumnUpdate -> rows == 1 || contiguous
            else -> false
        }

    private fun isResident(rows: Int): Boolean = rows >= LANE && rows < RESIDENT_BLOCKS * LANE

    private const val MINIMUM_BLOCKS = 1

    private const val MULTI_DOT_GROUP = 8

    private const val COLUMN_UPDATE_GROUP = 8

    private const val RESIDENT_BLOCKS = 3

    private const val WIDE_GROUP = 4

    private const val NARROW_GROUP = 2
}
