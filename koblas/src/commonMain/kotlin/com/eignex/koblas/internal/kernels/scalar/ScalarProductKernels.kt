@file:Suppress("LongParameterList") // Primitive windows carry arrays, offsets, strides and extents.

package com.eignex.koblas.internal.kernels.scalar

import com.eignex.koblas.internal.kernels.PackedProductKernels
import com.eignex.koblas.internal.kernels.packsProductByWork
import com.eignex.koblas.internal.kernels.scaleProductWindow

/** Portable packed matrix product using a 4x4 micro-kernel with 4-chain edge accumulation. */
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
        var column = 0
        var bPanel = bOffset
        while (column < columns) {
            val presentColumns = minOf(SCALAR_PRODUCT_TILE, columns - column)
            var row = 0
            var aPanel = aOffset
            while (row < rows) {
                val presentRows = minOf(SCALAR_PRODUCT_TILE, rows - row)
                val target = cOffset + row + column * ldc
                if (presentRows == SCALAR_PRODUCT_TILE) {
                    tile4x4(depth, packedA, aPanel, packedB, bPanel, alpha, c, target, ldc, presentColumns)
                } else {
                    edgeTile(
                        depth, packedA, aPanel, packedB, bPanel, alpha, c, target, ldc, presentRows, presentColumns,
                    )
                }
                row += SCALAR_PRODUCT_TILE
                aPanel += aGroupStride
            }
            column += SCALAR_PRODUCT_TILE
            bPanel += bGroupStride
        }
    }

    private fun tile4x4(
        depth: Int,
        a: DoubleArray,
        aOffset: Int,
        b: DoubleArray,
        bOffset: Int,
        alpha: Double,
        c: DoubleArray,
        cOffset: Int,
        ldc: Int,
        presentColumns: Int,
    ) {
        var c00 = 0.0
        var c10 = 0.0
        var c20 = 0.0
        var c30 = 0.0
        var c01 = 0.0
        var c11 = 0.0
        var c21 = 0.0
        var c31 = 0.0
        var c02 = 0.0
        var c12 = 0.0
        var c22 = 0.0
        var c32 = 0.0
        var c03 = 0.0
        var c13 = 0.0
        var c23 = 0.0
        var c33 = 0.0
        var ap = aOffset
        var bp = bOffset
        var step = 0
        while (step < depth) {
            val a0 = a[ap]
            val a1 = a[ap + 1]
            val a2 = a[ap + 2]
            val a3 = a[ap + 3]
            val b0 = b[bp]
            c00 += a0 * b0
            c10 += a1 * b0
            c20 += a2 * b0
            c30 += a3 * b0
            val b1 = b[bp + 1]
            c01 += a0 * b1
            c11 += a1 * b1
            c21 += a2 * b1
            c31 += a3 * b1
            val b2 = b[bp + 2]
            c02 += a0 * b2
            c12 += a1 * b2
            c22 += a2 * b2
            c32 += a3 * b2
            val b3 = b[bp + 3]
            c03 += a0 * b3
            c13 += a1 * b3
            c23 += a2 * b3
            c33 += a3 * b3
            ap += SCALAR_PRODUCT_TILE
            bp += SCALAR_PRODUCT_TILE
            step++
        }
        c[cOffset] += alpha * c00
        c[cOffset + 1] += alpha * c10
        c[cOffset + 2] += alpha * c20
        c[cOffset + 3] += alpha * c30
        if (presentColumns > 1) {
            val col1 = cOffset + ldc
            c[col1] += alpha * c01
            c[col1 + 1] += alpha * c11
            c[col1 + 2] += alpha * c21
            c[col1 + 3] += alpha * c31
        }
        if (presentColumns > 2) {
            val col2 = cOffset + 2 * ldc
            c[col2] += alpha * c02
            c[col2 + 1] += alpha * c12
            c[col2 + 2] += alpha * c22
            c[col2 + 3] += alpha * c32
        }
        if (presentColumns > 3) {
            val col3 = cOffset + 3 * ldc
            c[col3] += alpha * c03
            c[col3 + 1] += alpha * c13
            c[col3 + 2] += alpha * c23
            c[col3 + 3] += alpha * c33
        }
    }

    private fun edgeTile(
        depth: Int,
        a: DoubleArray,
        aOffset: Int,
        b: DoubleArray,
        bOffset: Int,
        alpha: Double,
        c: DoubleArray,
        cOffset: Int,
        ldc: Int,
        presentRows: Int,
        presentColumns: Int,
    ) {
        for (column in 0 until presentColumns) {
            val target = cOffset + column * ldc
            for (row in 0 until presentRows) {
                var s0 = 0.0
                var s1 = 0.0
                var s2 = 0.0
                var s3 = 0.0
                var ap = aOffset + row
                var bp = bOffset + column
                var step = 0
                while (step + 4 <= depth) {
                    s0 += a[ap] * b[bp]
                    s1 += a[ap + SCALAR_PRODUCT_TILE] * b[bp + SCALAR_PRODUCT_TILE]
                    s2 += a[ap + 2 * SCALAR_PRODUCT_TILE] * b[bp + 2 * SCALAR_PRODUCT_TILE]
                    s3 += a[ap + 3 * SCALAR_PRODUCT_TILE] * b[bp + 3 * SCALAR_PRODUCT_TILE]
                    ap += 4 * SCALAR_PRODUCT_TILE
                    bp += 4 * SCALAR_PRODUCT_TILE
                    step += 4
                }
                while (step < depth) {
                    s0 += a[ap] * b[bp]
                    ap += SCALAR_PRODUCT_TILE
                    bp += SCALAR_PRODUCT_TILE
                    step++
                }
                c[target + row] += alpha * ((s0 + s1) + (s2 + s3))
            }
        }
    }
}

private const val SCALAR_PRODUCT_TILE: Int = 4
