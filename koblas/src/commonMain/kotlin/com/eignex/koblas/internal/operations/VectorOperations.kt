@file:Suppress("TooManyFunctions", "LongParameterList")

package com.eignex.koblas.internal.operations

import com.eignex.koblas.*
import com.eignex.koblas.internal.kernels.kernels
import com.eignex.koblas.internal.kernels.vectorKernels
import com.eignex.koblas.internal.storage.dense.sameVectorMapping
import com.eignex.koblas.internal.storage.dense.windowsOverlap
import com.eignex.koblas.internal.storage.requireVectorWindow

internal fun KoblasEngine.dotDenseWindow(
    n: Int,
    x: DoubleArray,
    xOffset: Int,
    xStride: Int,
    y: DoubleArray,
    yOffset: Int,
    yStride: Int,
): Double {
    requireVectorWindow(x.size, xOffset, n, xStride, "dot x")
    requireVectorWindow(y.size, yOffset, n, yStride, "dot y")
    return kernels.vectorKernels.dot(x, xOffset, y, yOffset, n, xStride, yStride)
}

internal fun KoblasEngine.copyDenseWindow(
    n: Int,
    x: DoubleArray,
    xOffset: Int,
    xStride: Int,
    y: DoubleArray,
    yOffset: Int,
    yStride: Int,
) {
    requireVectorWindow(x.size, xOffset, n, xStride, "copy x")
    requireVectorWindow(y.size, yOffset, n, yStride, "copy y")
    if (n == 0 || sameVectorMapping(x, xOffset, n, xStride, y, yOffset, n, yStride)) return
    val aliased = windowsOverlap(x, xOffset, n, xStride, y, yOffset, n, yStride)
    stagedWindow(null, x, xOffset, n, xStride, aliased) { xv, xo, xs ->
        kernels.vectorKernels.copy(xv, xo, y, yOffset, n, xs, yStride)
    }
}

internal fun KoblasEngine.axpyDenseWindow(
    n: Int,
    alpha: Double,
    x: DoubleArray,
    xOffset: Int,
    xStride: Int,
    y: DoubleArray,
    yOffset: Int,
    yStride: Int,
) {
    requireVectorWindow(x.size, xOffset, n, xStride, "axpy x")
    requireVectorWindow(y.size, yOffset, n, yStride, "axpy y")
    if (alpha == 0.0 || n == 0) return
    val aliased = !sameVectorMapping(x, xOffset, n, xStride, y, yOffset, n, yStride) &&
        windowsOverlap(x, xOffset, n, xStride, y, yOffset, n, yStride)
    stagedWindow(null, x, xOffset, n, xStride, aliased) { xv, xo, xs ->
        kernels.vectorKernels.axpy(y, yOffset, alpha, xv, xo, n, yStride, xs)
    }
}

internal fun KoblasEngine.scaleDenseWindow(n: Int, alpha: Double, x: DoubleArray, xOffset: Int, xStride: Int) {
    requireVectorWindow(x.size, xOffset, n, xStride, "scale x")
    if (alpha == 1.0 || n == 0) return
    kernels.vectorKernels.scale(x, xOffset, alpha, n, xStride)
}

internal fun KoblasEngine.nrm2DenseWindow(n: Int, x: DoubleArray, xOffset: Int, xStride: Int): Double {
    requireVectorWindow(x.size, xOffset, n, xStride, "nrm2 x")
    return kernels.vectorKernels.nrm2(x, xOffset, n, xStride)
}

internal fun KoblasEngine.asumDenseWindow(n: Int, x: DoubleArray, xOffset: Int, xStride: Int): Double {
    requireVectorWindow(x.size, xOffset, n, xStride, "asum x")
    return kernels.vectorKernels.asum(x, xOffset, n, xStride)
}

internal fun KoblasEngine.sumDenseWindow(n: Int, x: DoubleArray, xOffset: Int, xStride: Int): Double {
    requireVectorWindow(x.size, xOffset, n, xStride, "sum x")
    return kernels.vectorKernels.sum(x, xOffset, n, xStride)
}

internal fun KoblasEngine.iamaxDenseWindow(n: Int, x: DoubleArray, xOffset: Int, xStride: Int): Int {
    requireVectorWindow(x.size, xOffset, n, xStride, "iamax x")
    return kernels.vectorKernels.iamax(x, xOffset, n, xStride)
}

internal fun KoblasEngine.rotDenseWindow(
    n: Int,
    x: DoubleArray,
    xOffset: Int,
    xStride: Int,
    y: DoubleArray,
    yOffset: Int,
    yStride: Int,
    c: Double,
    s: Double,
) {
    requireVectorWindow(x.size, xOffset, n, xStride, "rot x")
    requireVectorWindow(y.size, yOffset, n, yStride, "rot y")
    kernels.vectorKernels.rot(x, xOffset, y, yOffset, n, c, s, xStride, yStride)
}

internal fun KoblasEngine.swapDenseWindow(
    n: Int,
    x: DoubleArray,
    xOffset: Int,
    xStride: Int,
    y: DoubleArray,
    yOffset: Int,
    yStride: Int,
) {
    requireVectorWindow(x.size, xOffset, n, xStride, "swap x")
    requireVectorWindow(y.size, yOffset, n, yStride, "swap y")
    kernels.vectorKernels.swap(x, xOffset, y, yOffset, n, xStride, yStride)
}
