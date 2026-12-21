@file:Suppress("LongParameterList")

package com.eignex.koblas.dense

import com.eignex.koblas.internal.kernels.*
import com.eignex.koblas.koblas

internal class DiagonalCall(
    val start: Int,
    val size: Int,
    val transposed: Boolean,
    val lower: Boolean,
    val solve: Boolean,
)

internal class RecordingTriangles(private val delegate: TriangularKernels) : TriangularKernels {
    override fun rightHandSideGroup(order: Int, sides: Int): Int = delegate.rightHandSideGroup(order, sides)

    override fun gathersRightHandSides(rhsStride: Int, order: Int, sides: Int): Boolean =
        delegate.gathersRightHandSides(
            rhsStride,
            order,
            sides,
        )

    val blocks: MutableList<DiagonalCall> = ArrayList()

    override val name: String get() = "recording(${delegate.name})"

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
        blocks.add(DiagonalCall(start, size, transposed, lower, solve))
        delegate.diagonal(
            solve, t, n, start, size, transposed, lower, unitDiag, x, xOffset, orderStride, rhsStride, sides, tOffset,
        )
    }
}
