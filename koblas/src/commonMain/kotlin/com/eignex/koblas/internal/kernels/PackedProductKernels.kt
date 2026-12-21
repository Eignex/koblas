@file:Suppress("LongParameterList")

package com.eignex.koblas.internal.kernels

internal interface PackedProductKernels {
    val name: String
    val id: String get() = name

    /** The bodies a [productBlock] of these extents reaches, in the order its row sweep takes them. */
    fun implementationsFor(rows: Int, columns: Int, depth: Int): List<String> =
        if (rows <= 0 || columns <= 0 || depth <= 0) emptyList() else listOf(name)

    val tileRows: Int
    val tileColumns: Int

    fun packsProduct(rows: Int, columns: Int, depth: Int): Boolean

    /**
     * `C = alpha · A · B + beta · C`. Pack [packedA] in groups of [tileRows] rows and [packedB] in groups of
     * [tileColumns] columns.
     */
    fun productBlock(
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
    ): Unit
}

// Packing generally paid off above this work threshold on the measured host. Thin shapes can still lose.
internal fun packsProductByWork(rows: Int, columns: Int, depth: Int, tileRows: Int, tileColumns: Int): Boolean =
    rows >= tileRows && columns >= tileColumns &&
        rows.toLong() * columns * depth >= PACKED_PRODUCT_MINIMUM_WORK

internal const val PACKED_PRODUCT_MINIMUM_WORK: Long = 32L * 32L * 32L

// Scale once to keep branches out of tile writeback. Multiplying by zero would preserve old NaNs.
internal fun scaleProductWindow(beta: Double, c: DoubleArray, cOffset: Int, ldc: Int, rows: Int, columns: Int) {
    if (beta == 1.0) return
    for (column in 0 until columns) {
        val at = cOffset + column * ldc
        if (beta == 0.0) c.fill(0.0, at, at + rows) else for (i in 0 until rows) c[at + i] *= beta
    }
}
