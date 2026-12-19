@file:Suppress("LongParameterList") // BLAS operands and window parameters.

package com.eignex.koblas.internal.operations

import com.eignex.koblas.*
import com.eignex.koblas.internal.engine.hostForCall
import com.eignex.koblas.internal.kernels.kernels
import com.eignex.koblas.internal.scheduling.dense.*
import com.eignex.koblas.internal.storage.BufferPool
import com.eignex.koblas.internal.storage.dense.*
import com.eignex.koblas.internal.storage.requireMatrixWindow

/** Shared GEMM validation, alias preparation and arithmetic dispatch. */
internal fun KoblasEngine.multiplyDenseMatrices(
    m: Int,
    n: Int,
    k: Int,
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    transposeA: Boolean,
    b: DoubleArray,
    bOffset: Int,
    ldb: Int,
    transposeB: Boolean,
    beta: Double,
    c: DoubleArray,
    cOffset: Int,
    ldc: Int,
) {
    val aRows = if (transposeA) k else m
    val aCols = if (transposeA) m else k
    val bRows = if (transposeB) n else k
    val bCols = if (transposeB) k else n
    requireMatrixWindow(a.size, aOffset, aRows, aCols, lda, "gemm A")
    requireMatrixWindow(b.size, bOffset, bRows, bCols, ldb, "gemm B")
    requireMatrixWindow(c.size, cOffset, m, n, ldc, "gemm C")
    val borrowed = !isWholeMatrix(a, aOffset, aRows, aCols, lda) ||
        !isWholeMatrix(b, bOffset, bRows, bCols, ldb) ||
        !isWholeMatrix(c, cOffset, m, n, ldc)
    val backend = kernels
    val routed = backend.hostForCall(EngineImplementation.Gemm, m, n, k, borrowed)
    val pool = if (routed == null && m > 0 && n > 0 && k > 0 && alpha != 0.0) BufferPool() else null
    prepareProduct(
        alpha, a, aOffset, aRows, aCols, lda, b, bOffset, bRows, bCols, ldb,
        beta, c, cOffset, m, n, ldc, k, null, null, null, pool,
    ) { av, ao, ald, bv, bo, bld ->
        if (routed != null) {
            routed.cblasGemm(
                alpha, av, ao, aRows, aCols, ald, transposeA,
                bv, bo, bRows, bCols, bld, transposeB, beta,
                c, cOffset, m, n, ldc,
            )
        } else {
            backend.scheduleGemm(
                alpha, av, ao, ald, transposeA, bv, bo, bld, transposeB, k, beta, c, cOffset,
                ldc, m, n, pool,
            )
        }
    }
}

/** Shared selected-triangle product preparation and arithmetic dispatch. */
internal fun KoblasEngine.multiplyDenseMatricesInTriangle(
    n: Int,
    k: Int,
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    transposeA: Boolean,
    b: DoubleArray,
    bOffset: Int,
    ldb: Int,
    transposeB: Boolean,
    beta: Double,
    c: DoubleArray,
    cOffset: Int,
    ldc: Int,
    lower: Boolean,
) {
    val aRows = if (transposeA) k else n
    val aCols = if (transposeA) n else k
    val bRows = if (transposeB) n else k
    val bCols = if (transposeB) k else n
    requireMatrixWindow(a.size, aOffset, aRows, aCols, lda, "gemmt A")
    requireMatrixWindow(b.size, bOffset, bRows, bCols, ldb, "gemmt B")
    requireMatrixWindow(c.size, cOffset, n, n, ldc, "gemmt C")
    val borrowed = !isWholeMatrix(a, aOffset, aRows, aCols, lda) ||
        !isWholeMatrix(b, bOffset, bRows, bCols, ldb) ||
        !isWholeMatrix(c, cOffset, n, n, ldc)
    val backend = kernels
    val routed = backend.hostForCall(EngineImplementation.Gemmt, n, n, k, borrowed)
    val pool = if (routed == null && n > 0 && k > 0 && alpha != 0.0) BufferPool() else null
    prepareProduct(
        alpha, a, aOffset, aRows, aCols, lda, b, bOffset, bRows, bCols, ldb,
        beta, c, cOffset, n, n, ldc, k, lower, null, null, pool,
    ) { av, ao, ald, bv, bo, bld ->
        if (routed != null) {
            routed.cblasGemmt(
                alpha, av, ao, aRows, aCols, ald, transposeA,
                bv, bo, bRows, bCols, bld, transposeB, beta,
                c, cOffset, n, n, ldc, symmetricStructure(lower),
            )
        } else {
            backend.scheduleGemmt(
                alpha, av, ao, ald, transposeA, bv, bo, bld, transposeB, k, beta, c, cOffset,
                ldc, n, n, lower, pool,
            )
        }
    }
}

/** Shared symmetric product preparation, including a full snapshot for shared operand mappings. */
internal fun KoblasEngine.multiplySymmetricMatrices(
    m: Int,
    n: Int,
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    b: DoubleArray,
    bOffset: Int,
    ldb: Int,
    beta: Double,
    c: DoubleArray,
    cOffset: Int,
    ldc: Int,
    lower: Boolean,
    right: Boolean,
) {
    val order = if (right) n else m
    requireMatrixWindow(a.size, aOffset, order, order, lda, "symm A")
    requireMatrixWindow(b.size, bOffset, m, n, ldb, "symm B")
    requireMatrixWindow(c.size, cOffset, m, n, ldc, "symm C")
    val borrowed = !isWholeMatrix(a, aOffset, order, order, lda) ||
        !isWholeMatrix(b, bOffset, m, n, ldb) ||
        !isWholeMatrix(c, cOffset, m, n, ldc)
    val backend = kernels
    val routed = backend.hostForCall(EngineImplementation.Symm, m, n, order, borrowed)
    val pool = if (routed == null && m > 0 && n > 0 && order > 0 && alpha != 0.0) BufferPool() else null
    val aTriangle = if (sameRegion(a, aOffset, order, order, lda, b, bOffset, m, n, ldb)) null else lower
    prepareProduct(
        alpha, a, aOffset, order, order, lda, b, bOffset, m, n, ldb,
        beta, c, cOffset, m, n, ldc, order, null, aTriangle, this, pool,
    ) { av, ao, ald, bv, bo, bld ->
        if (routed != null) {
            routed.cblasSymm(
                alpha, av, ao, order, order, ald, symmetricStructure(lower),
                bv, bo, m, n, bld, beta, c, cOffset, m, n, ldc, right,
            )
        } else {
            backend.scheduleSymm(
                alpha, av, ao, ald, order, bv, bo, bld, beta, c, cOffset, ldc,
                m, n, lower, right, pool,
            )
        }
    }
}

/** Shared symmetric rank-k preparation and arithmetic dispatch. */
internal fun KoblasEngine.updateSymmetricRankK(
    n: Int,
    k: Int,
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    transpose: Boolean,
    beta: Double,
    c: DoubleArray,
    cOffset: Int,
    ldc: Int,
    lower: Boolean,
) {
    val aRows = if (transpose) k else n
    val aCols = if (transpose) n else k
    requireMatrixWindow(a.size, aOffset, aRows, aCols, lda, "syrk A")
    requireMatrixWindow(c.size, cOffset, n, n, ldc, "syrk C")
    val backend = kernels
    val borrowed = !isWholeMatrix(a, aOffset, aRows, aCols, lda) || !isWholeMatrix(c, cOffset, n, n, ldc)
    val routed = backend.hostForCall(EngineImplementation.Syrk, n, n, k, borrowed)
    val pool = if (routed == null && n > 0 && k > 0 && alpha != 0.0) BufferPool() else null
    prepareProduct(
        alpha, a, aOffset, aRows, aCols, lda, a, aOffset, aRows, aCols, lda,
        beta, c, cOffset, n, n, ldc, k, lower, null, null, pool,
    ) { values, offset, ald, _, _, _ ->
        if (routed != null) {
            routed.cblasSyrk(
                alpha, values, offset, aRows, aCols, ald, transpose, beta,
                c, cOffset, n, n, ldc, symmetricStructure(lower),
            )
        } else {
            backend.scheduleSyrk(
                alpha, values, offset, ald, transpose, k, beta, c, cOffset, ldc,
                n, n, lower, pool,
            )
        }
    }
}

/** Shared symmetric rank-two-k preparation and arithmetic dispatch. */
internal fun KoblasEngine.updateSymmetricRankTwoK(
    n: Int,
    k: Int,
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    b: DoubleArray,
    bOffset: Int,
    ldb: Int,
    transpose: Boolean,
    beta: Double,
    c: DoubleArray,
    cOffset: Int,
    ldc: Int,
    lower: Boolean,
) {
    val aRows = if (transpose) k else n
    val aCols = if (transpose) n else k
    requireMatrixWindow(a.size, aOffset, aRows, aCols, lda, "syr2k A")
    requireMatrixWindow(b.size, bOffset, aRows, aCols, ldb, "syr2k B")
    requireMatrixWindow(c.size, cOffset, n, n, ldc, "syr2k C")
    val borrowed = !isWholeMatrix(a, aOffset, aRows, aCols, lda) ||
        !isWholeMatrix(b, bOffset, aRows, aCols, ldb) ||
        !isWholeMatrix(c, cOffset, n, n, ldc)
    val backend = kernels
    val routed = backend.hostForCall(EngineImplementation.Syr2k, n, n, k, borrowed)
    val pool = if (routed == null && n > 0 && k > 0 && alpha != 0.0) BufferPool() else null
    prepareProduct(
        alpha, a, aOffset, aRows, aCols, lda, b, bOffset, aRows, aCols, ldb,
        beta, c, cOffset, n, n, ldc, k, lower, null, null, pool,
    ) { av, ao, ald, bv, bo, bld ->
        if (routed != null) {
            routed.cblasSyr2k(
                alpha, av, ao, aRows, aCols, ald,
                bv, bo, aRows, aCols, bld, transpose, beta,
                c, cOffset, n, n, ldc, symmetricStructure(lower),
            )
        } else {
            backend.scheduleSyr2k(
                alpha, av, ao, ald, bv, bo, bld, transpose, k, beta, c, cOffset,
                ldc, n, n, lower, pool,
            )
        }
    }
}

/** Shared triangular solve and multiply preparation and arithmetic dispatch. */
internal fun KoblasEngine.applyDenseTriangularMatrix(
    m: Int,
    n: Int,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    b: DoubleArray,
    bOffset: Int,
    ldb: Int,
    lower: Boolean,
    transpose: Boolean,
    unitDiag: Boolean,
    right: Boolean,
    alpha: Double,
    solve: Boolean,
) {
    val order = if (right) n else m
    val operation = if (solve) EngineImplementation.Trsm else EngineImplementation.Trmm
    val backend = kernels
    val borrowed = !isWholeMatrix(a, aOffset, order, order, lda) || !isWholeMatrix(b, bOffset, m, n, ldb)
    val routed = backend.hostForCall(operation, m, n, order, borrowed)
    val pool = if (routed == null && m > 0 && n > 0 && order > 0 && alpha != 0.0) BufferPool() else null
    prepareTriangularMatrix(
        a, aOffset, order, lda, b, bOffset, m, n, ldb, lower, unitDiag, right, alpha,
        if (solve) "trsm" else "trmm", pool,
    ) { values, offset, ald ->
        val structure = triangle(lower, unitDiag)
        if (routed != null) {
            routed.cblasTriangularMatrix(
                operation, alpha, values, offset, order, order, ald, structure, transpose,
                b, bOffset, m, n, ldb, right,
            )
        } else {
            backend.scheduleTriangularMatrix(
                alpha, values, offset, ald, order, structure, transpose,
                b, bOffset, ldb, m, n, right, solve, pool,
            )
        }
    }
}
