@file:Suppress("LongParameterList") // Independent windows and extents.

package com.eignex.koblas.internal.scheduling

import com.eignex.koblas.internal.kernels.KernelSet
import com.eignex.koblas.internal.kernels.TriangularKernels
import com.eignex.koblas.internal.storage.BufferPool
import com.eignex.koblas.internal.storage.borrow

/*
 * Triangular solve and multiply from either side share one normalized triangle `M`.
 * A right-side call flips the transpose because `X · op(T) = B` is `op(T)ᵀ · x = b` per row.
 * Traversal and product windows then follow `M`'s dependencies.
 */

/** Diagonal substitution depth. */
internal const val TRIANGULAR_DIAGONAL_BLOCK: Int = 64

/** Substitute each diagonal block before its disjoint product update. */
internal inline fun forEachTriangularBlock(
    order: Int,
    block: Int,
    lower: Boolean,
    solve: Boolean,
    action: (start: Int, size: Int, restStart: Int, restCount: Int) -> Unit,
) {
    val ascending = solve == lower
    forEachPanel(order, block) { offset, size ->
        val start = if (ascending) offset else order - offset - size
        action(start, size, if (ascending) start + size else 0, order - offset - size)
    }
}

/**
 * Triangular solve or multiply over coefficients already staged against overlap with [b].
 * Scale right-hand sides by [alpha] before substitution; other placements may round differently.
 */
internal fun KernelSet.scheduleTriangularMatrix(
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    order: Int,
    lower: Boolean,
    unitDiag: Boolean,
    transpose: Boolean,
    b: DoubleArray,
    bOffset: Int,
    ldb: Int,
    rows: Int,
    columns: Int,
    right: Boolean,
    solve: Boolean,
    arrays: BufferPool? = if (order > TRIANGULAR_DIAGONAL_BLOCK) BufferPool() else null,
) {
    scaleRegion(b, bOffset, rows, columns, ldb, alpha)
    val sides = if (right) rows else columns
    val flip = transpose != right
    val mLower = lower != flip
    val orderStride = if (right) ldb else 1
    val rhsStride = if (right) 1 else ldb
    val block = minOf(TRIANGULAR_DIAGONAL_BLOCK, order)
    val triangles = triangular
    val group = maxOf(1, minOf(sides, triangles.rightHandSideGroup(block, sides)))
    val gathers = triangles.gathersRightHandSides(rhsStride, block, sides)
    arrays.borrow(if (gathers) block * group else 0) { gathered ->
        forEachTriangularBlock(order, block, mLower, solve) { start, size, restStart, restCount ->
            diagonalStep(
                triangles, a, lda, aOffset, start, size, flip, mLower, unitDiag, solve,
                b, bOffset, orderStride, rhsStride, sides, group, gathers, gathered,
            )
            if (restCount > 0) {
                triangularUpdate(
                    this, solve, a, lda, aOffset, flip, b, bOffset, ldb,
                    sides, right, start, size, restStart, restCount, arrays,
                )
            }
        }
    }
}

private fun diagonalStep(
    triangles: TriangularKernels,
    t: DoubleArray,
    order: Int,
    tOffset: Int,
    start: Int,
    size: Int,
    transposed: Boolean,
    lower: Boolean,
    unitDiag: Boolean,
    solve: Boolean,
    b: DoubleArray,
    bOffset: Int,
    orderStride: Int,
    rhsStride: Int,
    sides: Int,
    group: Int,
    gathers: Boolean,
    gathered: DoubleArray,
) {
    forEachPanel(sides, group) { first, lanes ->
        val origin = bOffset + start * orderStride + first * rhsStride
        if (!gathers) {
            triangles.diagonal(
                solve, t, order, start, size, transposed, lower, unitDiag,
                b, origin, orderStride, rhsStride, lanes, tOffset,
            )
        } else {
            if (orderStride == 1) {
                for (lane in 0 until lanes) {
                    val col = origin + lane * rhsStride
                    var into = lane
                    for (p in 0 until size) {
                        gathered[into] = b[col + p]
                        into += lanes
                    }
                }
            } else {
                for (p in 0 until size) {
                    val from = origin + p * orderStride
                    val into = p * lanes
                    for (lane in 0 until lanes) gathered[into + lane] = b[from + lane * rhsStride]
                }
            }
            triangles.diagonal(
                solve, t, order, start, size, transposed, lower, unitDiag,
                gathered, 0, lanes, 1, lanes, tOffset,
            )
            if (orderStride == 1) {
                for (lane in 0 until lanes) {
                    val col = origin + lane * rhsStride
                    var from = lane
                    for (p in 0 until size) {
                        b[col + p] = gathered[from]
                        from += lanes
                    }
                }
            } else {
                for (p in 0 until size) {
                    val to = origin + p * orderStride
                    val from = p * lanes
                    for (lane in 0 until lanes) b[to + lane * rhsStride] = gathered[from + lane]
                }
            }
        }
    }
}

private fun triangularUpdate(
    kernels: KernelSet,
    solve: Boolean,
    t: DoubleArray,
    order: Int,
    tOffset: Int,
    transposed: Boolean,
    b: DoubleArray,
    bOffset: Int,
    ldb: Int,
    sides: Int,
    right: Boolean,
    start: Int,
    size: Int,
    restStart: Int,
    restCount: Int,
    arrays: BufferPool?,
) {
    // A solve updates the remaining rows from the solved block. A multiply reads them into this block.
    val coefficient = if (solve) -1.0 else 1.0
    val targetStart = if (solve) restStart else start
    val targetCount = if (solve) restCount else size
    val sourceStart = if (solve) start else restStart
    val sourceCount = if (solve) size else restCount
    val triangleOffset = tOffset + triangleWindow(order, transposed, targetStart, sourceStart)
    if (right) {
        productWindow(
            kernels, coefficient, b, bOffset + sourceStart * ldb, ldb, false,
            t, triangleOffset, order, !transposed, 1.0,
            b, bOffset + targetStart * ldb, ldb, sides, targetCount, sourceCount,
            null, arrays,
        )
    } else {
        productWindow(
            kernels, coefficient, t, triangleOffset, order, transposed,
            b, bOffset + sourceStart, ldb, false, 1.0,
            b, bOffset + targetStart, ldb, targetCount, sides, sourceCount,
            null, arrays,
        )
    }
}

internal fun triangleWindow(order: Int, transposed: Boolean, rowStart: Int, columnStart: Int): Int =
    if (transposed) columnStart + rowStart * order else rowStart + columnStart * order

internal inline fun forEachTrianglePanel(
    n: Int,
    group: Int,
    lower: Boolean,
    fromDiagonal: Boolean,
    action: (start: Int, width: Int, window: Int, rows: Int) -> Unit,
) {
    val diagonal = if (fromDiagonal) 1 else 0
    forEachPanel(n, group) { start, width ->
        val window = if (lower) start + width - diagonal else 0
        action(start, width, window, if (lower) n - window else start + diagonal)
    }
}

/** Vector substitution depth, independent of [TRIANGULAR_DIAGONAL_BLOCK]. */
internal const val TRIANGULAR_VECTOR_BLOCK: Int = 64
