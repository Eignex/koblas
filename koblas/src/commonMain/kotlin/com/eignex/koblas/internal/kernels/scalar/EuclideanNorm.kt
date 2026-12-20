package com.eignex.koblas.internal.kernels.scalar

import kotlin.math.abs
import kotlin.math.sqrt

private const val MIN_NORMAL = 2.2250738585072014e-308

/**
 * Euclidean norm of the run v(off until off + len), using finite-range scaling (BLAS `dnrm2`).
 * When a plain sum of squares overflows or underflows, a second pass factors out the largest magnitude.
 */
internal fun euclideanNorm(v: DoubleArray, off: Int, stride: Int, len: Int): Double {
    var s = 0.0
    var iv = off
    for (i in 0 until len) {
        val x = v[iv]
        s += x * x
        iv += stride
    }
    return normFromSquares(v, off, stride, len, s)
}

/**
 * Subnormal squares can add up to a normal sum while accumulating rounding error in every term.
 * Rescale when the mean square is subnormal, comparing without dividing a tiny sum.
 */
internal fun normFromSquares(v: DoubleArray, off: Int, stride: Int, len: Int, squares: Double): Double {
    if (squares.isFinite() && squares >= MIN_NORMAL * len) return sqrt(squares)
    return rescaledEuclideanNorm(len, squares) { v[off + it * stride] }
}

/** Inline indexed access keeps range protection shared without gathering or allocating adapters. */
private inline fun rescaledEuclideanNorm(len: Int, squares: Double, value: (Int) -> Double): Double {
    var maximum = 0.0
    for (i in 0 until len) {
        val magnitude = abs(value(i))
        if (magnitude > maximum) maximum = magnitude
    }
    if (maximum == 0.0 || maximum.isInfinite()) return sqrt(squares)
    var scaledSquares = 0.0
    for (i in 0 until len) {
        val scaled = value(i) / maximum
        scaledSquares += scaled * scaled
    }
    return maximum * sqrt(scaledSquares)
}
