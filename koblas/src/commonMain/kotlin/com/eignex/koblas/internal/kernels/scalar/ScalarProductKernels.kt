@file:Suppress("LongParameterList") // Primitive windows carry arrays, offsets, strides and extents.

package com.eignex.koblas.internal.kernels.scalar

import com.eignex.koblas.internal.kernels.PackedProductKernels
import com.eignex.koblas.internal.kernels.packsProductByWork
import com.eignex.koblas.internal.kernels.scaleProductWindow

/** Portable packed matrix product. */
internal object ScalarProductKernels : PackedProductKernels {
    override val name: String = "scalar"
    override val id: String = "portable"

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
}

/** Width of the row and column groups in the scalar engine's packed operands. */
private const val SCALAR_PRODUCT_TILE: Int = 4
