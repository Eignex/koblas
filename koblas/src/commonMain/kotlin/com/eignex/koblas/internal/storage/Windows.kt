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
    val firstOffset = (if (aShorter) aOffset else bOffset).toLong()
    val firstCount = if (aShorter) aCount else bCount
    val firstStride = (if (aShorter) aStride else bStride).toLong()
    val secondOffset = (if (aShorter) bOffset else aOffset).toLong()
    val secondCount = (if (aShorter) bCount else aCount).toLong()
    val secondStride = (if (aShorter) bStride else aStride).toLong()
    for (i in 0 until firstCount) {
        val relative = firstOffset + i * firstStride - secondOffset
        if (relative % secondStride == 0L && relative / secondStride in 0L until secondCount) return true
    }
    return false
}

/** Identical logical vector addressing maps every index to the same backing element. */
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
