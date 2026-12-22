package com.eignex.koblas.internal.kernels.scalar

import kotlin.math.abs
import kotlin.math.nextUp
import kotlin.math.sqrt

private const val MIN_NORMAL = 2.2250738585072014e-308
private const val EXPONENT_MASK = 0x7ff0000000000000L
private const val SPLITTER = 134217729.0 // 2^27 + 1 for a 53-bit significand.

// Dekker's split recovers the rounding error in x*x without requiring hardware FMA.
// Only scaled values reach this helper, so multiplying by the splitter cannot overflow.
private fun squareError(x: Double, square: Double): Double {
    val split = SPLITTER * x
    val high = split - (split - x)
    val low = x - high
    return ((high * high - square) + 2.0 * high * low) + low * low
}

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
        val term = scaled * scaled
        val next = scaledSquares + term
        // Neumaier summation also handles a dominant component arriving late in a reversed window.
        val additionError = if (scaledSquares >= term) (scaledSquares - next) + term else (term - next) + scaledSquares
        correction += additionError + squareError(scaled, term)
        scaledSquares = next
        at += stride
    }
    // Rounding the sum before taking its root can change which side of overflow the norm lands on.
    // One Newton step uses the residual of the square to carry the correction through the root.
    val root = sqrt(scaledSquares + correction)
    val square = root * root
    val residual = (scaledSquares - square) + (correction - squareError(root, square))
    val result = scale * (root + residual / (2.0 * root))
    if (result >= Double.MAX_VALUE) {
        // The Newton step can round to exactly half a gap. Compare the compensated sum with
        // the squared overflow midpoint instead. In scaled units the next power of two is
        // finite, so last * next is exact and the midpoint squared is last * next + halfGap².
        val last = Double.MAX_VALUE / scale
        val next = last.nextUp()
        val halfGap = (next - last) * 0.5
        val excess = (scaledSquares - last * next) + correction
        return if (excess < halfGap * halfGap) Double.MAX_VALUE else Double.POSITIVE_INFINITY
    }
    return result
}
