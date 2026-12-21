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
        // Four-side updates defeat auto-vectorization on longer unit-stride non-transposed columns.
        val groupFour = transposed || orderStride != 1 || size <= UNIT_UPDATE_GROUP_LIMIT
        var r = 0
        if (solve) {
            if (groupFour) {
                while (r + 4 <= sides) {
                    val o0 = xOffset + r * rhsStride
                    solveFourSides(
                        t, n, base, size, transposed, lower, storedLower, unitDiag,
                        x, o0, o0 + rhsStride, o0 + 2 * rhsStride, o0 + 3 * rhsStride, orderStride,
                    )
                    r += 4
                }
            }
            while (r < sides) {
                if (orderStride == 1) {
                    solveSideUnit(
                        t, n, base, size, transposed, lower, storedLower, unitDiag, x, xOffset + r * rhsStride,
                    )
                } else {
                    solveSideStrided(
                        t, n, base, size, transposed, lower, storedLower, unitDiag,
                        x, xOffset + r * rhsStride, orderStride,
                    )
                }
                r++
            }
        } else {
            if (groupFour) {
                while (r + 4 <= sides) {
                    val o0 = xOffset + r * rhsStride
                    multiplyFourSides(
                        t, n, base, size, transposed, lower, storedLower, unitDiag,
                        x, o0, o0 + rhsStride, o0 + 2 * rhsStride, o0 + 3 * rhsStride, orderStride,
                    )
                    r += 4
                }
            }
            while (r < sides) {
                if (orderStride == 1) {
                    multiplySideUnit(
                        t, n, base, size, transposed, lower, storedLower, unitDiag, x, xOffset + r * rhsStride,
                    )
                } else {
                    multiplySideStrided(
                        t, n, base, size, transposed, lower, storedLower, unitDiag,
                        x, xOffset + r * rhsStride, orderStride,
                    )
                }
                r++
            }
        }
    }

    // In a stored column, either reduce the known entries or update the remaining ones.
    private fun solveFourSides(
        t: DoubleArray,
        n: Int,
        base: Int,
        size: Int,
        transposed: Boolean,
        lower: Boolean,
        storedLower: Boolean,
        unitDiag: Boolean,
        x: DoubleArray,
        o0: Int,
        o1: Int,
        o2: Int,
        o3: Int,
        orderStride: Int,
    ) {
        for (step in 0 until size) {
            val p = if (lower) step else size - 1 - step
            val column = base + p * n
            val from = if (storedLower) p + 1 else 0
            val end = if (storedLower) size else p
            val at0 = o0 + p * orderStride
            val at1 = o1 + p * orderStride
            val at2 = o2 + p * orderStride
            val at3 = o3 + p * orderStride
            var v0 = x[at0]
            var v1 = x[at1]
            var v2 = x[at2]
            var v3 = x[at3]
            if (transposed) {
                if (orderStride == 1) {
                    for (q in from until end) {
                        val tv = t[column + q]
                        v0 -= tv * x[o0 + q]
                        v1 -= tv * x[o1 + q]
                        v2 -= tv * x[o2 + q]
                        v3 -= tv * x[o3 + q]
                    }
                } else {
                    var off = from * orderStride
                    for (q in from until end) {
                        val tv = t[column + q]
                        v0 -= tv * x[o0 + off]
                        v1 -= tv * x[o1 + off]
                        v2 -= tv * x[o2 + off]
                        v3 -= tv * x[o3 + off]
                        off += orderStride
                    }
                }
            }
            if (!unitDiag) {
                val diag = t[column + p]
                v0 /= diag
                v1 /= diag
                v2 /= diag
                v3 /= diag
            }
            x[at0] = v0
            x[at1] = v1
            x[at2] = v2
            x[at3] = v3
            if (!transposed) {
                if (orderStride == 1) {
                    for (q in from until end) {
                        val tv = t[column + q]
                        x[o0 + q] -= tv * v0
                        x[o1 + q] -= tv * v1
                        x[o2 + q] -= tv * v2
                        x[o3 + q] -= tv * v3
                    }
                } else {
                    var off = from * orderStride
                    for (q in from until end) {
                        val tv = t[column + q]
                        x[o0 + off] -= tv * v0
                        x[o1 + off] -= tv * v1
                        x[o2 + off] -= tv * v2
                        x[o3 + off] -= tv * v3
                        off += orderStride
                    }
                }
            }
        }
    }

    private fun solveSideUnit(
        t: DoubleArray,
        n: Int,
        base: Int,
        size: Int,
        transposed: Boolean,
        lower: Boolean,
        storedLower: Boolean,
        unitDiag: Boolean,
        x: DoubleArray,
        origin: Int,
    ) {
        if (transposed) {
            for (step in 0 until size) {
                val p = if (lower) step else size - 1 - step
                val column = base + p * n
                val from = if (storedLower) p + 1 else 0
                val end = if (storedLower) size else p
                var value = x[origin + p]
                for (q in from until end) value -= t[column + q] * x[origin + q]
                if (!unitDiag) value /= t[column + p]
                x[origin + p] = value
            }
        } else {
            for (step in 0 until size) {
                val p = if (lower) step else size - 1 - step
                val column = base + p * n
                var value = x[origin + p]
                if (!unitDiag) value /= t[column + p]
                x[origin + p] = value
                val from = if (storedLower) p + 1 else 0
                val end = if (storedLower) size else p
                for (q in from until end) x[origin + q] -= t[column + q] * value
            }
        }
    }

    private fun solveSideStrided(
        t: DoubleArray,
        n: Int,
        base: Int,
        size: Int,
        transposed: Boolean,
        lower: Boolean,
        storedLower: Boolean,
        unitDiag: Boolean,
        x: DoubleArray,
        origin: Int,
        orderStride: Int,
    ) {
        for (step in 0 until size) {
            val p = if (lower) step else size - 1 - step
            val at = origin + p * orderStride
            val column = base + p * n
            val from = if (storedLower) p + 1 else 0
            val end = if (storedLower) size else p
            var value = x[at]
            if (transposed) {
                var xi = origin + from * orderStride
                for (q in from until end) {
                    value -= t[column + q] * x[xi]
                    xi += orderStride
                }
            }
            if (!unitDiag) value /= t[column + p]
            x[at] = value
            if (!transposed) {
                var xi = origin + from * orderStride
                for (q in from until end) {
                    x[xi] -= t[column + q] * value
                    xi += orderStride
                }
            }
        }
    }

    // Reverse the solve order to keep each input until its last use.
    private fun multiplyFourSides(
        t: DoubleArray,
        n: Int,
        base: Int,
        size: Int,
        transposed: Boolean,
        lower: Boolean,
        storedLower: Boolean,
        unitDiag: Boolean,
        x: DoubleArray,
        o0: Int,
        o1: Int,
        o2: Int,
        o3: Int,
        orderStride: Int,
    ) {
        for (step in 0 until size) {
            val p = if (lower) size - 1 - step else step
            val column = base + p * n
            val from = if (storedLower) p + 1 else 0
            val end = if (storedLower) size else p
            val at0 = o0 + p * orderStride
            val at1 = o1 + p * orderStride
            val at2 = o2 + p * orderStride
            val at3 = o3 + p * orderStride
            val own0 = x[at0]
            val own1 = x[at1]
            val own2 = x[at2]
            val own3 = x[at3]
            val diag = if (unitDiag) 1.0 else t[column + p]
            var v0 = if (unitDiag) own0 else diag * own0
            var v1 = if (unitDiag) own1 else diag * own1
            var v2 = if (unitDiag) own2 else diag * own2
            var v3 = if (unitDiag) own3 else diag * own3
            if (transposed) {
                if (orderStride == 1) {
                    for (q in from until end) {
                        val tv = t[column + q]
                        v0 += tv * x[o0 + q]
                        v1 += tv * x[o1 + q]
                        v2 += tv * x[o2 + q]
                        v3 += tv * x[o3 + q]
                    }
                } else {
                    var off = from * orderStride
                    for (q in from until end) {
                        val tv = t[column + q]
                        v0 += tv * x[o0 + off]
                        v1 += tv * x[o1 + off]
                        v2 += tv * x[o2 + off]
                        v3 += tv * x[o3 + off]
                        off += orderStride
                    }
                }
            } else {
                if (orderStride == 1) {
                    for (q in from until end) {
                        val tv = t[column + q]
                        x[o0 + q] += tv * own0
                        x[o1 + q] += tv * own1
                        x[o2 + q] += tv * own2
                        x[o3 + q] += tv * own3
                    }
                } else {
                    var off = from * orderStride
                    for (q in from until end) {
                        val tv = t[column + q]
                        x[o0 + off] += tv * own0
                        x[o1 + off] += tv * own1
                        x[o2 + off] += tv * own2
                        x[o3 + off] += tv * own3
                        off += orderStride
                    }
                }
            }
            x[at0] = v0
            x[at1] = v1
            x[at2] = v2
            x[at3] = v3
        }
    }

    private fun multiplySideUnit(
        t: DoubleArray,
        n: Int,
        base: Int,
        size: Int,
        transposed: Boolean,
        lower: Boolean,
        storedLower: Boolean,
        unitDiag: Boolean,
        x: DoubleArray,
        origin: Int,
    ) {
        if (transposed) {
            for (step in 0 until size) {
                val p = if (lower) size - 1 - step else step
                val column = base + p * n
                val from = if (storedLower) p + 1 else 0
                val end = if (storedLower) size else p
                val own = x[origin + p]
                var value = if (unitDiag) own else t[column + p] * own
                for (q in from until end) value += t[column + q] * x[origin + q]
                x[origin + p] = value
            }
        } else {
            for (step in 0 until size) {
                val p = if (lower) size - 1 - step else step
                val column = base + p * n
                val from = if (storedLower) p + 1 else 0
                val end = if (storedLower) size else p
                val own = x[origin + p]
                for (q in from until end) x[origin + q] += t[column + q] * own
                if (!unitDiag) x[origin + p] = t[column + p] * own
            }
        }
    }

    private fun multiplySideStrided(
        t: DoubleArray,
        n: Int,
        base: Int,
        size: Int,
        transposed: Boolean,
        lower: Boolean,
        storedLower: Boolean,
        unitDiag: Boolean,
        x: DoubleArray,
        origin: Int,
        orderStride: Int,
    ) {
        for (step in 0 until size) {
            val p = if (lower) size - 1 - step else step
            val at = origin + p * orderStride
            val column = base + p * n
            val from = if (storedLower) p + 1 else 0
            val end = if (storedLower) size else p
            val own = x[at]
            var value = if (unitDiag) own else t[column + p] * own
            if (transposed) {
                var xi = origin + from * orderStride
                for (q in from until end) {
                    value += t[column + q] * x[xi]
                    xi += orderStride
                }
            } else {
                var xi = origin + from * orderStride
                for (q in from until end) {
                    x[xi] += t[column + q] * own
                    xi += orderStride
                }
            }
            x[at] = value
        }
    }
}

private const val UNIT_UPDATE_GROUP_LIMIT: Int = 32
