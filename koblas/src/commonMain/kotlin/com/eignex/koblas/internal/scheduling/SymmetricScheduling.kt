@file:Suppress("LongParameterList")

package com.eignex.koblas.internal.scheduling

import com.eignex.koblas.internal.kernels.KernelSet
import com.eignex.koblas.internal.storage.BufferPool
import com.eignex.koblas.internal.storage.borrow

// Each off-diagonal strip contributes twice, once directly and once transposed. Only diagonal blocks need
// expansion into scratch.

internal const val SYMMETRIC_BLOCK: Int = 64

internal fun KernelSet.scheduleSymm(
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    order: Int,
    b: DoubleArray,
    bOffset: Int,
    ldb: Int,
    beta: Double,
    c: DoubleArray,
    cOffset: Int,
    ldc: Int,
    rows: Int,
    columns: Int,
    lower: Boolean,
    right: Boolean,
    arrays: BufferPool? = if (order > SYMMETRIC_BLOCK) BufferPool() else null,
) {
    scaleRegion(c, cOffset, rows, columns, ldc, beta)

    fun window(
        s: DoubleArray,
        at: Int,
        lds: Int,
        transposeS: Boolean,
        rowStart: Int,
        opRows: Int,
        columnStart: Int,
        opColumns: Int,
    ) {
        if (right) {
            productWindow(
                this, alpha, b, bOffset + rowStart * ldb, ldb, false,
                s, at, lds, transposeS, 1.0,
                c, cOffset + columnStart * ldc, ldc, rows, opColumns, opRows,
                null, arrays,
            )
        } else {
            productWindow(
                this, alpha, s, at, lds, transposeS,
                b, bOffset + columnStart, ldb, false, 1.0,
                c, cOffset + rowStart, ldc, opRows, columns, opColumns,
                null, arrays,
            )
        }
    }

    val block = minOf(SYMMETRIC_BLOCK, order)
    arrays.borrow(block * block) { square ->
        forEachTrianglePanel(order, block, lower, fromDiagonal = false) { start, size, stripStart, stripCount ->
            expandSymmetric(a, lda, lower, start, size, square, aOffset)
            window(square, 0, size, false, start, size, start, size)
            if (stripCount > 0) {
                val strip = aOffset + stripStart + start * lda
                window(a, strip, lda, false, stripStart, stripCount, start, size)
                window(a, strip, lda, true, start, size, stripStart, stripCount)
            }
        }
    }
}

private fun expandSymmetric(
    a: DoubleArray,
    lda: Int,
    lower: Boolean,
    start: Int,
    size: Int,
    square: DoubleArray,
    offset: Int,
) {
    val base = offset + start + start * lda
    if (lower) {
        for (column in 0 until size) {
            val col = base + column * lda
            val dstCol = column * size
            square[dstCol + column] = a[col + column]
            for (row in column + 1 until size) {
                val value = a[col + row]
                square[dstCol + row] = value
                square[row * size + column] = value
            }
        }
    } else {
        for (column in 0 until size) {
            val col = base + column * lda
            val dstCol = column * size
            for (row in 0 until column) {
                val value = a[col + row]
                square[dstCol + row] = value
                square[row * size + column] = value
            }
            square[dstCol + column] = a[col + column]
        }
    }
}
