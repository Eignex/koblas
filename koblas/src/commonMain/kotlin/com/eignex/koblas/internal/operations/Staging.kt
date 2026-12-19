@file:Suppress("LongParameterList") // Independent windows and extents.

package com.eignex.koblas.internal.operations

import com.eignex.koblas.internal.storage.*
import com.eignex.koblas.internal.storage.dense.*

/** [block] over [values], or over a copy of it when [aliased]. */
internal inline fun <T> staged(
    arrays: BufferPool?,
    values: DoubleArray,
    aliased: Boolean,
    block: (DoubleArray) -> T,
): T {
    if (!aliased) return block(values)
    return arrays.borrow(values.size) { copy ->
        values.copyInto(copy)
        block(copy)
    }
}

/** A matrix snapshot keeps its geometry in primitive fields rather than a temporary container. */
internal inline fun <T> stagedRegion(
    arrays: BufferPool?,
    aValues: DoubleArray,
    aOffset: Int,
    aRows: Int,
    aCols: Int,
    aLda: Int,
    destination: DoubleArray,
    lower: Boolean? = null,
    unitDiag: Boolean = false,
    block: (DoubleArray, Int, Int) -> T,
): T {
    if (aValues !== destination) return block(aValues, aOffset, aLda)
    return arrays.borrow(entryCount(aRows, aCols)) { copy ->
        copyTriangle(aRows, aCols, lower, unitDiag, copy) { i, j -> aValues[aOffset + i + j * aLda] }
        block(copy, 0, aRows)
    }
}

/** Primitive snapshot geometry for exact rectangle overlap, excluding the parent's padding. */
internal inline fun <T> stagedRegion(
    arrays: BufferPool?,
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
    lower: Boolean? = null,
    unitDiag: Boolean = false,
    block: (DoubleArray, Int, Int) -> T,
): T {
    if (!regionsOverlap(aValues, aOffset, aRows, aCols, aLda, bValues, bOffset, bRows, bCols, bLda)) {
        return block(aValues, aOffset, aLda)
    }
    return stagedRegion(arrays, aValues, aOffset, aRows, aCols, aLda, bValues, lower, unitDiag, block)
}

/** Snapshot logical entries into a loan without creating a temporary vector descriptor. */
internal inline fun <T> stagedWindow(
    arrays: BufferPool?,
    values: DoubleArray,
    offset: Int,
    size: Int,
    stride: Int,
    aliased: Boolean,
    block: (DoubleArray, Int, Int) -> T,
): T {
    if (!aliased) return block(values, offset, stride)
    return arrays.borrow(size) { copy ->
        for (i in 0 until size) copy[i] = values[offset + i * stride]
        block(copy, 0, 1)
    }
}

/** Matrix snapshots against a vector preserve primitive geometry for every backend. */
internal inline fun <T> stagedRegionAgainst(
    arrays: BufferPool?,
    aValues: DoubleArray,
    aOffset: Int,
    aRows: Int,
    aCols: Int,
    aLda: Int,
    vecValues: DoubleArray,
    vecOffset: Int,
    vecSize: Int,
    vecStride: Int,
    lower: Boolean? = null,
    unitDiag: Boolean = false,
    block: (DoubleArray, Int, Int) -> T,
): T {
    if (!regionWindowOverlap(aValues, aOffset, aRows, aCols, aLda, vecValues, vecOffset, vecSize, vecStride)) {
        return block(aValues, aOffset, aLda)
    }
    return stagedRegion(arrays, aValues, aOffset, aRows, aCols, aLda, vecValues, lower, unitDiag, block)
}

/** Primitive window pair with one loan for identical mappings, even for single entries with different strides. */
internal inline fun <T> stagedWindows(
    arrays: BufferPool?,
    x: DoubleArray,
    xOffset: Int,
    xSize: Int,
    xStride: Int,
    xAliased: Boolean,
    y: DoubleArray,
    yOffset: Int,
    ySize: Int,
    yStride: Int,
    yAliased: Boolean,
    block: (DoubleArray, Int, Int, DoubleArray, Int, Int) -> T,
): T = stagedWindow(arrays, x, xOffset, xSize, xStride, xAliased) { xv, xo, xs ->
    if (sameVectorMapping(x, xOffset, xSize, xStride, y, yOffset, ySize, yStride)) {
        block(xv, xo, xs, xv, xo, xs)
    } else {
        stagedWindow(arrays, y, yOffset, ySize, yStride, yAliased) { yv, yo, ys -> block(xv, xo, xs, yv, yo, ys) }
    }
}

/**
 * Writes the [lower] or upper triangle of a [rows] by [columns] operand, or all of it when [lower] is null,
 * into [copy] with [rows] as its leading dimension. A [unitDiag] diagonal is written as 1 without calling
 * [entry]; the other triangle is neither read nor written.
 */
internal inline fun copyTriangle(
    rows: Int,
    columns: Int,
    lower: Boolean?,
    unitDiag: Boolean,
    copy: DoubleArray,
    entry: (i: Int, j: Int) -> Double,
) {
    for (j in 0 until columns) {
        val first = selectedRowStart(j, rows, lower)
        val last = selectedRowEnd(j, rows, lower)
        for (i in first until last) copy[i + j * rows] = if (unitDiag && i == j) 1.0 else entry(i, j)
    }
}
