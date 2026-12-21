package com.eignex.koblas.internal.host

import kotlin.math.abs

internal object Cblas {
    const val COL_MAJOR: Int = 102

    const val NO_TRANS: Int = 111
    const val TRANS: Int = 112

    const val UPPER: Int = 121
    const val LOWER: Int = 122

    const val NON_UNIT: Int = 131
    const val UNIT: Int = 132

    const val LEFT: Int = 141
    const val RIGHT: Int = 142
}

internal fun transposeFor(transpose: Boolean): Int = if (transpose) Cblas.TRANS else Cblas.NO_TRANS

internal fun uploFor(lower: Boolean): Int = if (lower) Cblas.LOWER else Cblas.UPPER

internal fun diagFor(unitDiag: Boolean): Int = if (unitDiag) Cblas.UNIT else Cblas.NON_UNIT

internal fun sideFor(rightSide: Boolean): Int = if (rightSide) Cblas.RIGHT else Cblas.LEFT

/** A singleton never advances, and its legal stride may have an unrepresentable positive magnitude. */
internal fun positiveIncrement(stride: Int, size: Int): Int = if (size == 1) 1 else abs(stride)

// BLAS expects the lowest address even for negative strides and computes the logical start itself.
internal fun baseIndex(offset: Int, stride: Int, size: Int): Int =
    if (size <= 1 || stride >= 0) offset else offset + (size - 1) * stride
