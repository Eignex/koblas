@file:Suppress("TooManyFunctions", "LongParameterList")

package com.eignex.koblas.internal.kernels.scalar

import com.eignex.koblas.*
import com.eignex.koblas.EngineImplementation
import com.eignex.koblas.internal.kernels.*
import com.eignex.koblas.internal.kernels.scalar.dense.*

/** Complete portable arithmetic, independent of every accelerated provider. */
internal object ScalarEngine : EngineKernels {
    override val name: String = "scalar"
    override val id: String = "portable"
    override val implementations = EngineImplementation.entries.toSet()

    override fun dot(
        a: DoubleArray,
        aOff: Int,
        b: DoubleArray,
        bOff: Int,
        len: Int,
        aStride: Int,
        bStride: Int,
    ): Double = scalarDot(a, aOff, aStride, b, bOff, bStride, len)

    override fun axpy(
        y: DoubleArray,
        yOff: Int,
        alpha: Double,
        x: DoubleArray,
        xOff: Int,
        len: Int,
        yStride: Int,
        xStride: Int,
    ): Unit = scalarAxpy(y, yOff, yStride, alpha, x, xOff, xStride, len)

    override fun scale(v: DoubleArray, vOff: Int, alpha: Double, len: Int, vStride: Int): Unit =
        scalarScale(v, vOff, vStride, alpha, len)

    override fun nrm2(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Double = euclideanNorm(v, vOff, vStride, len)

    override fun asum(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Double = absoluteSum(v, vOff, vStride, len)

    override fun iamax(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Int = scalarIamax(v, vOff, vStride, len)

    override fun rot(
        x: DoubleArray,
        xOff: Int,
        y: DoubleArray,
        yOff: Int,
        len: Int,
        c: Double,
        s: Double,
        xStride: Int,
        yStride: Int,
    ) = scalarRot(x, xOff, y, yOff, len, c, s, xStride, yStride)

    override fun swap(
        a: DoubleArray,
        aOff: Int,
        b: DoubleArray,
        bOff: Int,
        len: Int,
        aStride: Int,
        bStride: Int,
    ): Unit = scalarSwap(a, aOff, aStride, b, bOff, bStride, len)

    override fun copy(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int, len: Int, aStride: Int, bStride: Int) =
        scalarCopy(a, aOff, b, bOff, len, aStride, bStride)

    override fun sum(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Double = scalarSum(v, vOff, vStride, len)

    /** Share each vector load across four dot/update columns, or two coupled/rank columns. */
    override fun executionGroup(work: PanelWork, rows: Int, columns: Int, contiguous: Boolean): Int {
        val preferred = when (work) {
            PanelWork.CoupledDotUpdate, PanelWork.RankUpdate -> PANEL_NARROW_GROUP
            PanelWork.MultiDot, PanelWork.ColumnUpdate -> PANEL_WIDE_GROUP
        }
        return if (columns <= 0) 1 else minOf(preferred, columns)
    }

    /** Scalar access gains nothing from staging a strided window. */
    override fun prefersContiguous(work: PanelWork, rows: Int, columns: Int): Boolean = false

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
    ) = scalarMultiDot(alpha, a, aOffset, lda, x, xOffset, xStride, rows, columns, beta, y, yOffset, yStride)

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
    ) = scalarColumnUpdate(alpha, a, aOffset, lda, x, xOffset, xStride, rows, columns, y, yOffset, yStride)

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
    ) = scalarCoupledUpdateDot(
        alpha, a, aOffset, lda, x, xOffset, rows, columns, y, yOffset, coefficients, coefficientOffset,
        sums, sumOffset, xStride, yStride, coefficientStride, sumStride,
    )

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
    ) = scalarRankUpdate(
        alpha, a, aOffset, lda, x, xOffset, xStride, rows, columns, coefficients, coefficientOffset,
        coefficientStride,
    )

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
    ) = scalarRankTwoUpdate(
        alpha, a, aOffset, lda, x, xOffset, xStride, y, yOffset, yStride, rows, columns, u, uOffset,
        uStride, v, vOffset, vStride,
    )

    override val tileRows: Int get() = SCALAR_PRODUCT_TILE

    override val tileColumns: Int get() = SCALAR_PRODUCT_TILE

    override fun packsProduct(rows: Int, columns: Int, depth: Int): Boolean =
        packsProductByWork(rows, columns, depth, tileRows, tileColumns)

    override fun productBlock(
        alpha: Double,
        packedA: DoubleArray,
        aOffset: Int,
        aGroupStride: Int,
        packedB: DoubleArray,
        bOffset: Int,
        bGroupStride: Int,
        rows: Int,
        columns: Int,
        depth: Int,
        beta: Double,
        c: DoubleArray,
        cOffset: Int,
        ldc: Int,
    ) {
        if (rows <= 0 || columns <= 0) return
        scaleProductWindow(beta, c, cOffset, ldc, rows, columns)
        if (depth <= 0) return
        for (column in 0 until columns) {
            val bStart = bOffset + column / SCALAR_PRODUCT_TILE * bGroupStride + column % SCALAR_PRODUCT_TILE
            for (row in 0 until rows) {
                val aStart = aOffset + row / SCALAR_PRODUCT_TILE * aGroupStride + row % SCALAR_PRODUCT_TILE
                var sum = 0.0
                for (step in 0 until depth) {
                    sum += packedA[aStart + step * SCALAR_PRODUCT_TILE] * packedB[bStart + step * SCALAR_PRODUCT_TILE]
                }
                c[cOffset + row + column * ldc] += alpha * sum
            }
        }
    }

    override fun rightHandSideGroup(order: Int, sides: Int): Int = if (sides > 0) sides else 1

    override fun gathersRightHandSides(rhsStride: Int, order: Int, sides: Int): Boolean = false

    override fun diagonalSolve(
        t: DoubleArray,
        n: Int,
        start: Int,
        size: Int,
        transposed: Boolean,
        lower: Boolean,
        unitDiag: Boolean,
        x: DoubleArray,
        xOffset: Int,
        orderStride: Int,
        rhsStride: Int,
        sides: Int,
        tOffset: Int,
    ) = scalarDiagonalSolve(
        t, n, start, size, transposed, lower, unitDiag, x, xOffset, orderStride, rhsStride, sides, tOffset,
    )

    override fun diagonalMultiply(
        t: DoubleArray,
        n: Int,
        start: Int,
        size: Int,
        transposed: Boolean,
        lower: Boolean,
        unitDiag: Boolean,
        x: DoubleArray,
        xOffset: Int,
        orderStride: Int,
        rhsStride: Int,
        sides: Int,
        tOffset: Int,
    ) = scalarDiagonalMultiply(
        t, n, start, size, transposed, lower, unitDiag, x, xOffset, orderStride, rhsStride, sides, tOffset,
    )
}

/** Width of the row and column groups in the scalar engine's packed operands. */
private const val SCALAR_PRODUCT_TILE: Int = 4
