@file:Suppress("LongParameterList") // Primitive windows carry arrays, offsets, strides and extents.

package com.eignex.koblas.internal.kernels.scalar

import com.eignex.koblas.internal.kernels.PackedProductKernels
import com.eignex.koblas.internal.kernels.packsProductByWork
import com.eignex.koblas.internal.kernels.scaleProductWindow

/** Portable packed matrix product using a 4x3 register-tiled micro-kernel that fits in 16 FP registers. */
internal object ScalarProductKernels : PackedProductKernels {
    override val name: String = "scalar"
    override val id: String = "portable"

    override val tileRows: Int get() = SCALAR_TILE_ROWS

    override val tileColumns: Int get() = SCALAR_TILE_COLUMNS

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
            val presentColumns = minOf(SCALAR_TILE_COLUMNS, columns - column)
            var row = 0
            var aPanel = aOffset
            while (row < rows) {
                val presentRows = minOf(SCALAR_TILE_ROWS, rows - row)
                val target = cOffset + row + column * ldc
                if (presentRows == SCALAR_TILE_ROWS) {
                    tile4x3(depth, packedA, aPanel, packedB, bPanel, alpha, c, target, ldc, presentColumns)
                } else {
                    edgeTile(
                        depth, packedA, aPanel, packedB, bPanel, alpha, c, target, ldc, presentRows, presentColumns,
                    )
                }
                row += SCALAR_TILE_ROWS
                aPanel += aGroupStride
            }
            column += SCALAR_TILE_COLUMNS
            bPanel += bGroupStride
        }
    }

    /** Twelve accumulators plus three right entries and one streamed left entry stay within 16 FP registers. */
    private fun tile4x3(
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
        var ap = aOffset
        var bp = bOffset
        var step = 0
        while (step + 2 <= depth) {
            var b0 = b[bp]
            var b1 = b[bp + 1]
            var b2 = b[bp + 2]
            var av = a[ap]
            c00 += av * b0
            c01 += av * b1
            c02 += av * b2
            av = a[ap + 1]
            c10 += av * b0
            c11 += av * b1
            c12 += av * b2
            av = a[ap + 2]
            c20 += av * b0
            c21 += av * b1
            c22 += av * b2
            av = a[ap + 3]
            c30 += av * b0
            c31 += av * b1
            c32 += av * b2
            b0 = b[bp + 3]
            b1 = b[bp + 4]
            b2 = b[bp + 5]
            av = a[ap + 4]
            c00 += av * b0
            c01 += av * b1
            c02 += av * b2
            av = a[ap + 5]
            c10 += av * b0
            c11 += av * b1
            c12 += av * b2
            av = a[ap + 6]
            c20 += av * b0
            c21 += av * b1
            c22 += av * b2
            av = a[ap + 7]
            c30 += av * b0
            c31 += av * b1
            c32 += av * b2
            ap += 2 * SCALAR_TILE_ROWS
            bp += 2 * SCALAR_TILE_COLUMNS
            step += 2
        }
        if (step < depth) {
            val b0 = b[bp]
            val b1 = b[bp + 1]
            val b2 = b[bp + 2]
            var av = a[ap]
            c00 += av * b0
            c01 += av * b1
            c02 += av * b2
            av = a[ap + 1]
            c10 += av * b0
            c11 += av * b1
            c12 += av * b2
            av = a[ap + 2]
            c20 += av * b0
            c21 += av * b1
            c22 += av * b2
            av = a[ap + 3]
            c30 += av * b0
            c31 += av * b1
            c32 += av * b2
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
                    s1 += a[ap + SCALAR_TILE_ROWS] * b[bp + SCALAR_TILE_COLUMNS]
                    s2 += a[ap + 2 * SCALAR_TILE_ROWS] * b[bp + 2 * SCALAR_TILE_COLUMNS]
                    s3 += a[ap + 3 * SCALAR_TILE_ROWS] * b[bp + 3 * SCALAR_TILE_COLUMNS]
                    ap += 4 * SCALAR_TILE_ROWS
                    bp += 4 * SCALAR_TILE_COLUMNS
                    step += 4
                }
                while (step < depth) {
                    s0 += a[ap] * b[bp]
                    ap += SCALAR_TILE_ROWS
                    bp += SCALAR_TILE_COLUMNS
                    step++
                }
                c[target + row] += alpha * ((s0 + s1) + (s2 + s3))
            }
        }
    }
}

/** Row group width in the scalar engine's packed left panels. */
private const val SCALAR_TILE_ROWS: Int = 4

/** Column group width in the scalar engine's packed right panels. */
private const val SCALAR_TILE_COLUMNS: Int = 3
