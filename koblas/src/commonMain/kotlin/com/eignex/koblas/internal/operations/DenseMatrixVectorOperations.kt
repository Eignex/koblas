@file:Suppress("LongParameterList") // BLAS operands and window parameters.

package com.eignex.koblas.internal.operations

import com.eignex.koblas.KoblasEngine
import com.eignex.koblas.internal.engine.EngineImplementation.*
import com.eignex.koblas.internal.scheduling.*
import com.eignex.koblas.internal.storage.isWholeMatrix

/** Shared validation and alias preparation supply stable windows to owned and host arithmetic. */
internal fun KoblasEngine.multiplyMatrixVector(
    m: Int,
    n: Int,
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    x: DoubleArray,
    xOffset: Int,
    xStride: Int,
    beta: Double,
    y: DoubleArray,
    yOffset: Int,
    yStride: Int,
    transpose: Boolean,
) {
    val operation = if (transpose) GemvTransposed else Gemv
    val host = hostForCall(operation, m, n, 1, !isWholeMatrix(a, aOffset, m, n, lda))
    prepareMatrixVector(
        m, n, alpha, a, aOffset, lda, transpose,
        x, xOffset, xStride, beta, y, yOffset, yStride, null, "gemv",
    ) { av, ao, ald, xv, xo, xs ->
        if (host != null) {
            host.cblasGemv(alpha, av, ao, m, n, ald, transpose, xv, xo, xs, beta, y, yOffset, yStride)
        } else {
            requireNotNull(roles).scheduleGemv(
                alpha, av, ao, ald, m, n, xv, xo, xs, beta, y, yOffset, yStride, transpose,
            )
        }
    }
}

internal fun KoblasEngine.multiplySymmetricVector(
    n: Int,
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    x: DoubleArray,
    xOffset: Int,
    xStride: Int,
    beta: Double,
    y: DoubleArray,
    yOffset: Int,
    yStride: Int,
    lower: Boolean,
) {
    val host = hostForCall(Symv, n, n, 1, !isWholeMatrix(a, aOffset, n, n, lda))
    prepareMatrixVector(
        n, n, alpha, a, aOffset, lda, false,
        x, xOffset, xStride, beta, y, yOffset, yStride, lower, "symv",
    ) { av, ao, ald, xv, xo, xs ->
        if (host != null) {
            host.cblasSymv(alpha, av, ao, n, ald, lower, xv, xo, xs, beta, y, yOffset, yStride)
        } else {
            requireNotNull(roles).scheduleSymv(alpha, av, ao, ald, n, xv, xo, xs, beta, y, yOffset, yStride, lower)
        }
    }
}

internal fun KoblasEngine.updateDenseRank(
    m: Int,
    n: Int,
    alpha: Double,
    x: DoubleArray,
    xOffset: Int,
    xStride: Int,
    y: DoubleArray,
    yOffset: Int,
    yStride: Int,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
) {
    val host = hostForCall(Ger, m, n, 1, !isWholeMatrix(a, aOffset, m, n, lda))
    prepareRankUpdate(
        m, n, alpha, x, xOffset, xStride, y, yOffset, yStride, a, aOffset, lda, "ger",
    ) { xv, xo, xs, yv, yo, ys ->
        if (host != null) {
            host.cblasGer(alpha, xv, xo, xs, yv, yo, ys, a, aOffset, m, n, lda)
        } else {
            requireNotNull(roles).scheduleGer(alpha, xv, xo, xs, yv, yo, ys, a, aOffset, lda, m, n)
        }
    }
}

internal fun KoblasEngine.updateSymmetricRank(
    n: Int,
    alpha: Double,
    x: DoubleArray,
    xOffset: Int,
    xStride: Int,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    lower: Boolean,
) {
    val host = hostForCall(Syr, n, n, 1, !isWholeMatrix(a, aOffset, n, n, lda))
    prepareRankUpdate(
        n, n, alpha, x, xOffset, xStride, x, xOffset, xStride, a, aOffset, lda, "syr",
    ) { xv, xo, xs, _, _, _ ->
        if (host != null) {
            host.cblasSyr(alpha, xv, xo, xs, a, aOffset, n, lda, lower)
        } else {
            requireNotNull(roles).scheduleSyr(alpha, xv, xo, xs, a, aOffset, lda, n, lower)
        }
    }
}

internal fun KoblasEngine.updateSymmetricRankTwo(
    n: Int,
    alpha: Double,
    x: DoubleArray,
    xOffset: Int,
    xStride: Int,
    y: DoubleArray,
    yOffset: Int,
    yStride: Int,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    lower: Boolean,
) {
    val host = hostForCall(Syr2, n, n, 1, !isWholeMatrix(a, aOffset, n, n, lda))
    prepareRankUpdate(
        n, n, alpha, x, xOffset, xStride, y, yOffset, yStride, a, aOffset, lda, "syr2",
    ) { xv, xo, xs, yv, yo, ys ->
        if (host != null) {
            host.cblasSyr2(alpha, xv, xo, xs, yv, yo, ys, a, aOffset, n, lda, lower)
        } else {
            requireNotNull(roles).scheduleSyr2(alpha, xv, xo, xs, yv, yo, ys, a, aOffset, lda, n, lower)
        }
    }
}

internal fun KoblasEngine.applyTriangularVector(
    n: Int,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    x: DoubleArray,
    xOffset: Int,
    xStride: Int,
    lower: Boolean,
    transpose: Boolean,
    unitDiag: Boolean,
    solve: Boolean,
) {
    val operation = when {
        solve && transpose -> TrsvTransposed
        solve -> Trsv
        transpose -> TrmvTransposed
        else -> Trmv
    }
    val host = hostForCall(operation, n, n, 1, !isWholeMatrix(a, aOffset, n, n, lda))
    prepareTriangularVector(
        n, a, aOffset, lda, x, xOffset, xStride, lower, unitDiag, if (solve) "trsv" else "trmv",
    ) { av, ao, ald ->
        if (host != null) {
            host.cblasTriangularVector(
                if (solve) Trsv else Trmv, av, ao, n, ald, lower, unitDiag, transpose, x, xOffset, xStride,
            )
        } else if (solve) {
            requireNotNull(roles).scheduleTrsv(av, ao, ald, n, x, xOffset, xStride, lower, transpose, unitDiag)
        } else {
            requireNotNull(roles).scheduleTrmv(av, ao, ald, n, x, xOffset, xStride, lower, transpose, unitDiag)
        }
    }
}
