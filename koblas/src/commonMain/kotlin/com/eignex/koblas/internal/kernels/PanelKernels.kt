@file:Suppress("LongParameterList")

package com.eignex.koblas.internal.kernels

internal enum class PanelWork {
    MultiDot,
    ColumnUpdate,
    CoupledDotUpdate,
    RankUpdate,
}

internal interface PanelKernels {
    val name: String
    val id: String get() = name

    fun implementationFor(work: PanelWork, rows: Int, columns: Int, contiguous: Boolean = true): String = name

    /** Whether gathering a strided vector into contiguous scratch enables a faster multi-dot body. */
    fun gathersMultiDot(rows: Int): Boolean = false

    /** Recommended column count in `1..maxOf(1, columns)`, independent of the SIMD lane count. */
    fun executionGroup(work: PanelWork, rows: Int, columns: Int, contiguous: Boolean = true): Int

    /**
     * For each column, `y(c) = alpha · Σ a(i, c) · x(i) + beta · y(c)`. Zero rows still require writeback.
     * Zero [beta] must skip the read of [y].
     */
    fun multiDot(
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
    ): Unit

    /** `y(i) += Σ (alpha · x(c)) · a(i, c)`. */
    fun columnUpdate(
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
    ): Unit

    /**
     * Read each stored entry once for both halves of a symmetric product.
     * `y(i) += Σ (alpha · coefficients(c)) · a(i, c)` and `sums(c) += alpha · Σ a(i, c) · x(i)`.
     */
    fun coupledUpdateDot(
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
        xStride: Int = 1,
        yStride: Int = 1,
        coefficientStride: Int = 1,
        sumStride: Int = 1,
    ): Unit

    /** `a(i, c) += (alpha · coefficients(c)) · x(i)`. */
    fun rankUpdate(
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
    ): Unit

    /** `a(i, c) += alpha · (x(i) · u(c) + y(i) · v(c))`. */
    fun rankTwoUpdate(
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
    ): Unit
}
