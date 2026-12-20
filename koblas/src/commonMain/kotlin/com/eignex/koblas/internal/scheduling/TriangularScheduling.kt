@file:Suppress("LongParameterList") // Independent windows and extents.

package com.eignex.koblas.internal.scheduling

import com.eignex.koblas.internal.kernels.KernelSet
import com.eignex.koblas.internal.kernels.TriangularKernels
import com.eignex.koblas.internal.kernels.scalar.scalarScale
import com.eignex.koblas.internal.storage.BufferPool
import com.eignex.koblas.internal.storage.borrowOptional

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
    action: (
        start: Int,
        size: Int,
        targetStart: Int,
        targetCount: Int,
        sourceStart: Int,
        sourceCount: Int,
    ) -> Unit,
) {
    val ascending = if (solve) lower else !lower
    var boundary = if (ascending) 0 else order
    while (if (ascending) boundary < order else boundary > 0) {
        val start = if (ascending) {
            boundary
        } else if (boundary > block) {
            boundary - block
        } else {
            0
        }
        val end = if (ascending) if (order - boundary > block) boundary + block else order else boundary
        val size = end - start
        val restStart = if (ascending) end else 0
        val restCount = if (ascending) order - end else start
        if (solve) {
            action(start, size, restStart, restCount, start, size)
        } else {
            action(start, size, start, size, restStart, restCount)
        }
        boundary = if (ascending) end else start
    }
}

/**
 * Triangular solve or multiply over coefficients already staged against overlap with [b].
 * Scale right-hand sides by [alpha] before substitution; other placements may round differently.
 */
internal fun triangularMatrix(
    kernels: KernelSet,
    t: DoubleArray,
    order: Int,
    b: DoubleArray,
    ldb: Int,
    sides: Int,
    lower: Boolean,
    transpose: Boolean,
    unitDiag: Boolean,
    right: Boolean,
    alpha: Double,
    solve: Boolean,
    arrays: BufferPool?,
    tOffset: Int = 0,
    ldt: Int = order,
    bOffset: Int = 0,
) {
    if (alpha != 1.0) {
        val rows = if (right) sides else order
        val cols = if (right) order else sides
        if (ldb == rows) {
            scalarScale(b, bOffset, 1, alpha, rows * cols)
        } else {
            for (j in 0 until cols) scalarScale(b, bOffset + j * ldb, 1, alpha, rows)
        }
    }
    val flip = transpose != right
    val mLower = lower != flip
    val orderStride = if (right) ldb else 1
    val rhsStride = if (right) 1 else ldb
    val block = if (TRIANGULAR_DIAGONAL_BLOCK < order) TRIANGULAR_DIAGONAL_BLOCK else order
    val triangles = kernels.triangular
    val group = triangularGroup(triangles, block, sides)
    val gathers = triangles.gathersRightHandSides(rhsStride, block, sides)
    arrays.borrowOptional(if (gathers) block * group else 0) { gathered ->
        forEachTriangularBlock(order, block, mLower, solve) {
                start,
                size,
                targetStart,
                targetCount,
                sourceStart,
                sourceCount,
            ->
            diagonalStep(
                triangles, t, ldt, tOffset, start, size, flip, mLower, unitDiag, solve,
                b, bOffset, orderStride, rhsStride, sides, group, gathers, gathered,
            )
            if (targetCount > 0 && sourceCount > 0) {
                triangularUpdate(
                    kernels, if (solve) -1.0 else 1.0, t, ldt, tOffset, flip, b, bOffset, ldb,
                    sides, right, targetStart, targetCount, sourceStart, sourceCount, arrays,
                )
            }
        }
    }
}

internal fun triangularGroup(triangles: TriangularKernels, block: Int, sides: Int): Int {
    val recommended = triangles.rightHandSideGroup(block, sides)
    val bounded = if (recommended > sides) sides else recommended
    return if (bounded < 1) 1 else bounded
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
            substitute(
                triangles, solve, t, order, tOffset, start, size, transposed, lower, unitDiag,
                b, origin, orderStride, rhsStride, lanes,
            )
        } else {
            for (p in 0 until size) {
                val from = origin + p * orderStride
                val into = p * lanes
                for (lane in 0 until lanes) gathered[into + lane] = b[from + lane * rhsStride]
            }
            substitute(
                triangles, solve, t, order, tOffset, start, size, transposed, lower, unitDiag,
                gathered, 0, lanes, 1, lanes,
            )
            for (p in 0 until size) {
                val to = origin + p * orderStride
                val from = p * lanes
                for (lane in 0 until lanes) b[to + lane * rhsStride] = gathered[from + lane]
            }
        }
    }
}

private fun substitute(
    triangles: TriangularKernels,
    solve: Boolean,
    t: DoubleArray,
    order: Int,
    tOffset: Int,
    start: Int,
    size: Int,
    transposed: Boolean,
    lower: Boolean,
    unitDiag: Boolean,
    x: DoubleArray,
    xOffset: Int,
    orderStride: Int,
    rhsStride: Int,
    sides: Int,
) {
    if (solve) {
        triangles.diagonalSolve(
            t, order, start, size, transposed, lower, unitDiag, x, xOffset, orderStride, rhsStride, sides, tOffset,
        )
    } else {
        triangles.diagonalMultiply(
            t, order, start, size, transposed, lower, unitDiag, x, xOffset, orderStride, rhsStride, sides, tOffset,
        )
    }
}

private fun triangularUpdate(
    kernels: KernelSet,
    coefficient: Double,
    t: DoubleArray,
    order: Int,
    tOffset: Int,
    transposed: Boolean,
    b: DoubleArray,
    bOffset: Int,
    ldb: Int,
    sides: Int,
    right: Boolean,
    targetStart: Int,
    targetCount: Int,
    sourceStart: Int,
    sourceCount: Int,
    arrays: BufferPool?,
) {
    val triangleOffset = tOffset + triangleWindow(order, transposed, targetStart, sourceStart)
    if (right) {
        productWindow(
            kernels, coefficient, b, bOffset + sourceStart * ldb, ldb, false,
            t, triangleOffset, order, !transposed, 1.0,
            b, bOffset + targetStart * ldb, ldb, sides, targetCount, sourceCount,
            OutputTriangle.Full, arrays,
        )
    } else {
        productWindow(
            kernels, coefficient, t, triangleOffset, order, transposed,
            b, bOffset + sourceStart, ldb, false, 1.0,
            b, bOffset + targetStart, ldb, targetCount, sides, sourceCount,
            OutputTriangle.Full, arrays,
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
