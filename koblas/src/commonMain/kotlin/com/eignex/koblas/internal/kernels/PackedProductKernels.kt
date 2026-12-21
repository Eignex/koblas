@file:Suppress("LongParameterList") // Primitive arithmetic windows avoid per-call descriptors.

package com.eignex.koblas.internal.kernels

import com.eignex.koblas.internal.scheduling.packLeftPanel

/** Packed product arithmetic and its register tile geometry. */
internal interface PackedProductKernels {
    val name: String
    val id: String get() = name

    /** The bodies a [productBlock] of these extents reaches, in the order its row sweep takes them. */
    fun implementationsFor(rows: Int, columns: Int, depth: Int): List<String> =
        if (rows <= 0 || columns <= 0 || depth <= 0) emptyList() else listOf(name)

    /** Destination rows one register tile accumulates, which is the group a left panel is packed in. */
    val tileRows: Int

    /** Destination columns one register tile accumulates, which is the group a right panel is packed in. */
    val tileColumns: Int

    /** Whether a product of these logical extents is worth packing into this engine's tiles. */
    fun packsProduct(rows: Int, columns: Int, depth: Int): Boolean

    /** Packs one operand panel into [group]-wide micro-panels, padding incomplete trailing groups with zero. */
    fun packPanel(
        source: DoubleArray,
        sourceOffset: Int,
        lda: Int,
        transpose: Boolean,
        rowStart: Int,
        depthStart: Int,
        rows: Int,
        depth: Int,
        destination: DoubleArray,
        destinationOffset: Int,
        group: Int,
    ) = packLeftPanel(
        source, sourceOffset, lda, transpose, rowStart, depthStart, rows, depth, destination, destinationOffset, group,
    )

    /**
     * `C = alpha · A · B + beta · C` over one `rows` by `columns` window, accumulating `depth` steps.
     *
     * [packedA] holds the left operand in [tileRows]-wide groups and [packedB] the right in
     * [tileColumns]-wide ones. The destination window starts at [cOffset] with columns [ldc] apart.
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

/**
 * Whether tiled operand copies amortize their cost. Sub-tile extents and small products use panels.
 * The threshold reflects one measured host: packing generally won above it, while winners below it
 * varied within run-to-run noise. Some thin shapes still lose above it; no reliable extra filter emerged.
 */
internal fun packsProductByWork(rows: Int, columns: Int, depth: Int, tileRows: Int, tileColumns: Int): Boolean =
    rows >= tileRows && columns >= tileColumns &&
        rows.toLong() * columns * depth >= PACKED_PRODUCT_MINIMUM_WORK

/** Products at or above this many multiply-adds are packed. */
internal const val PACKED_PRODUCT_MINIMUM_WORK: Long = 32L * 32L * 32L

/**
 * Applies `C = beta · C` once before tiles accumulate, keeping their writeback free of multiplier branches.
 * Zero beta overwrites without reading: multiplying would retain old NaNs and violate the no-read contract.
 */
internal fun scaleProductWindow(beta: Double, c: DoubleArray, cOffset: Int, ldc: Int, rows: Int, columns: Int) {
    if (beta == 1.0) return
    for (column in 0 until columns) {
        val at = cOffset + column * ldc
        if (beta == 0.0) c.fill(0.0, at, at + rows) else for (i in 0 until rows) c[at + i] *= beta
    }
}
