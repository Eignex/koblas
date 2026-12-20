@file:Suppress("LongParameterList") // Primitive arithmetic windows avoid per-call descriptors.

package com.eignex.koblas.internal.kernels

/** Diagonal substitution arithmetic and right-hand-side layout recommendations. */
internal interface TriangularKernels {
    val name: String
    val id: String get() = name

    /** The bodies a diagonal block of [order] steps over [sides] right-hand sides reaches. */
    fun implementationsFor(order: Int, sides: Int, contiguous: Boolean): List<String> =
        if (order <= 0 || sides <= 0) emptyList() else listOf(name)

    /**
     * How many right-hand sides this engine recommends substituting at once, for a block of [order] steps
     * over [sides] of them. Always at least one and never more than [sides] when positive.
     */
    fun rightHandSideGroup(order: Int, sides: Int): Int

    /** Whether a group of right-hand sides this far apart is worth copying into adjacent storage first. */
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
