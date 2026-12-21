package com.eignex.koblas.internal.kernels.scalar

import kotlin.math.abs
import kotlin.math.sqrt

private const val MIN_NORMAL = 2.2250738585072014e-308
private const val EXPONENT_MASK = 0x7ff0000000000000L

/**
 * Subnormal squares can add up to a normal sum while accumulating rounding error in every term.
 * Rescale when the mean square is subnormal, comparing without dividing a tiny sum.
 */
internal fun normFromSquares(v: DoubleArray, off: Int, stride: Int, len: Int, squares: Double): Double {
    if (squares.isFinite() && squares >= MIN_NORMAL * len) return sqrt(squares)
    var maximum = 0.0
    var at = off
    for (i in 0 until len) {
        val magnitude = abs(v[at])
        if (magnitude > maximum) maximum = magnitude
        at += stride
    }
    if (maximum == 0.0 || maximum.isInfinite()) return sqrt(squares)
    // Power-of-two scaling avoids rounding the final product across the overflow boundary.
    // Even the smallest subnormal has a normal square after division by MIN_NORMAL.
    val scale = maxOf(MIN_NORMAL, Double.fromBits(maximum.toBits() and EXPONENT_MASK))
    var scaledSquares = 0.0
    var correction = 0.0
    at = off
    for (i in 0 until len) {
        val scaled = v[at] / scale
        // Compensate for many small squares rounding up against a dominant component.
        val term = scaled * scaled - correction
        val next = scaledSquares + term
        correction = (next - scaledSquares) - term
        scaledSquares = next
        at += stride
    }
    return scale * sqrt(scaledSquares)
}
