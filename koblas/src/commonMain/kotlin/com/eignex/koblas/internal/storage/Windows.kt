@file:Suppress("LongParameterList") // Independent windows and extents.

package com.eignex.koblas.internal.storage

/** First selected row in a column, clipped to the logical row extent. Null selects the full column. */
internal fun selectedRowStart(column: Int, rows: Int, lower: Boolean?): Int =
    if (lower == true) minOf(column, rows) else 0

/** Exclusive end of selected rows, clipped to the logical row extent. */
internal fun selectedRowEnd(column: Int, rows: Int, lower: Boolean?): Int =
    if (lower == false) minOf(column, rows - 1) + 1 else rows

/** Whether the logical matrix occupies the whole buffer in compact column-major order. */
internal fun isWholeMatrix(values: DoubleArray, offset: Int, rows: Int, cols: Int, lda: Int): Boolean =
    offset == 0 && lda == rows && values.size.toLong() == rows.toLong() * cols

/** Exact overlap of a vector window and the logical columns of a matrix region, ignoring column padding. */
internal fun regionWindowOverlap(
    matrix: DoubleArray,
    matrixOffset: Int,
    rows: Int,
    columns: Int,
    leadingDimension: Int,
    values: DoubleArray,
    offset: Int,
    count: Int,
    stride: Int,
): Boolean {
    if (matrix !== values || count == 0 || rows == 0 || columns == 0) return false
    val step = if (count <= 1) 1L else kotlin.math.abs(stride.toLong())
    val first = minOf(offset.toLong(), offset.toLong() + (count - 1L) * stride)
    val last = maxOf(offset.toLong(), offset.toLong() + (count - 1L) * stride)
    for (column in 0 until columns) {
        val from = matrixOffset.toLong() + column.toLong() * leadingDimension
        val until = from + rows
        val candidate = first + maxOf(0L, (from - first + step - 1) / step) * step
        if (candidate <= last && candidate < until) return true
    }
    return false
}

/** Whether two vector windows address at least one common buffer entry. */
internal fun windowsOverlap(
    aValues: DoubleArray,
    aOffset: Int,
    aCount: Int,
    aStride: Int,
    bValues: DoubleArray,
    bOffset: Int,
    bCount: Int,
    bStride: Int,
): Boolean {
    if (aValues !== bValues || aCount == 0 || bCount == 0) return false
    val aLast = aOffset.toLong() + (aCount - 1).toLong() * aStride
    val bLast = bOffset.toLong() + (bCount - 1).toLong() * bStride
    val low = maxOf(minOf(aOffset.toLong(), aLast), minOf(bOffset.toLong(), bLast))
    val high = minOf(maxOf(aOffset.toLong(), aLast), maxOf(bOffset.toLong(), bLast))
    if (low > high) return false
    val step = kotlin.math.abs(aStride.toLong())
    if (step == kotlin.math.abs(bStride.toLong())) return (aOffset.toLong() - bOffset) % step == 0L
    val aShorter = aCount <= bCount
    val firstOffset = if (aShorter) aOffset else bOffset
    val firstCount = if (aShorter) aCount else bCount
    val firstStride = if (aShorter) aStride else bStride
    val secondOffset = if (aShorter) bOffset else aOffset
    val secondCount = if (aShorter) bCount else aCount
    val secondStride = if (aShorter) bStride else aStride
    for (i in 0 until firstCount) {
        val relative = firstOffset + i * firstStride - secondOffset
        if (relative % secondStride == 0 && relative / secondStride in 0 until secondCount) return true
    }
    return false
}

/** Whether two logical rectangles touch, excluding the gaps between their columns. */
internal fun regionsOverlap(
    aValues: DoubleArray,
    aOffset: Int,
    aRows: Int,
    aCols: Int,
    aLda: Int,
    bValues: DoubleArray,
    bOffset: Int,
    bRows: Int,
    bCols: Int,
    bLda: Int,
): Boolean {
    if (aValues !== bValues || aRows == 0 || aCols == 0 || bRows == 0 || bCols == 0) return false
    var left = 0
    var right = 0
    while (left < aCols && right < bCols) {
        val aStart = aOffset + left * aLda
        val bStart = bOffset + right * bLda
        if (aStart < bStart + bRows && bStart < aStart + aRows) return true
        if (aStart < bStart) left++ else right++
    }
    return false
}

/** Whether two regions have identical logical-to-physical addressing. */
internal fun sameRegion(
    aValues: DoubleArray,
    aOffset: Int,
    aRows: Int,
    aCols: Int,
    aLda: Int,
    bValues: DoubleArray,
    bOffset: Int,
    bRows: Int,
    bCols: Int,
    bLda: Int,
): Boolean = aValues === bValues && aOffset == bOffset && aRows == bRows && aCols == bCols && aLda == bLda

/** Identical logical vector addressing can share one immutable snapshot. */
internal fun sameVectorMapping(
    aValues: DoubleArray,
    aOffset: Int,
    aSize: Int,
    aStride: Int,
    bValues: DoubleArray,
    bOffset: Int,
    bSize: Int,
    bStride: Int,
): Boolean = aValues === bValues && aOffset == bOffset && aSize == bSize && (aSize <= 1 || aStride == bStride)
