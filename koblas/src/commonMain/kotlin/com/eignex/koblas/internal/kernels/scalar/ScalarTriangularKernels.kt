@file:Suppress("LongParameterList") // Primitive windows carry arrays, offsets, strides and extents.

package com.eignex.koblas.internal.kernels.scalar

import com.eignex.koblas.internal.kernels.TriangularKernels

/** Portable diagonal substitution and multiplication. */
internal object ScalarTriangularKernels : TriangularKernels {
    override val name: String = "scalar"
    override val id: String = "portable"

    override fun rightHandSideGroup(order: Int, sides: Int): Int = if (sides > 0) sides else 1

    override fun gathersRightHandSides(rhsStride: Int, order: Int, sides: Int): Boolean = false

    override fun diagonal(
        solve: Boolean,
        t: DoubleArray,
        n: Int,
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
        tOffset: Int,
    ) {
        val base = tOffset + start + start * n
        val storedLower = lower != transposed

        // In a stored column, either reduce the known entries or update the remaining ones.
        fun solveSide(origin: Int) {
            for (step in 0 until size) {
                val p = if (lower) step else size - 1 - step
                val at = origin + p * orderStride
                val column = base + p * n
                val from = if (storedLower) p + 1 else 0
                val end = if (storedLower) size else p
                var value = x[at]
                if (transposed) {
                    for (q in from until end) value -= t[column + q] * x[origin + q * orderStride]
                }
                if (!unitDiag) value /= t[column + p]
                x[at] = value
                if (!transposed) {
                    for (q in from until end) x[origin + q * orderStride] -= t[column + q] * value
                }
            }
        }

        // Reverse the solve order to keep each input until its last use.
        fun multiplySide(origin: Int) {
            for (step in 0 until size) {
                val p = if (lower) size - 1 - step else step
                val at = origin + p * orderStride
                val column = base + p * n
                val from = if (storedLower) p + 1 else 0
                val end = if (storedLower) size else p
                val own = x[at]
                var value = if (unitDiag) own else t[column + p] * own
                if (transposed) {
                    for (q in from until end) value += t[column + q] * x[origin + q * orderStride]
                } else {
                    for (q in from until end) x[origin + q * orderStride] += t[column + q] * own
                }
                x[at] = value
            }
        }

        if (solve) {
            for (r in 0 until sides) solveSide(xOffset + r * rhsStride)
        } else {
            for (r in 0 until sides) multiplySide(xOffset + r * rhsStride)
        }
    }
}
