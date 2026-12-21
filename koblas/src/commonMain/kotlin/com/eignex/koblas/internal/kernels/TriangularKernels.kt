@file:Suppress("LongParameterList")

package com.eignex.koblas.internal.kernels

internal interface TriangularKernels {
    val name: String
    val id: String get() = name

    fun implementationsFor(order: Int, sides: Int, contiguous: Boolean): List<String> =
        if (order <= 0 || sides <= 0) emptyList() else listOf(name)

    /** Recommended number of right-hand sides in `1..maxOf(1, sides)`. */
    fun rightHandSideGroup(order: Int, sides: Int): Int

    fun gathersRightHandSides(rhsStride: Int, order: Int, sides: Int): Boolean

    /**
     * Solves `M · X = B` when [solve] is true, or multiplies `X = M · X` otherwise, in place.
     * [lower] describes the effective triangle after transposition. A [unitDiag] diagonal is never read.
     */
    fun diagonal(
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
        tOffset: Int = 0,
    ): Unit
}
