@file:Suppress("LongParameterList") // Validated BLAS operands and portable matrix schedules.

package com.eignex.koblas.internal.scheduling

import com.eignex.koblas.internal.kernels.KernelSet
import com.eignex.koblas.internal.operations.scaleRegion
import com.eignex.koblas.internal.storage.BufferPool

/*
 * Every entry point here runs inside its routine's preparation, which has already settled an empty
 * destination, an empty shared dimension and a zero alpha, so each one starts at the arithmetic.
 */

/**
 * The product itself, over operands already staged against an overlap with the destination.
 *
 * A destination with one column or one row is a matrix-vector product, so it runs as [scheduleGemv]
 * arithmetic over the matrix operand.
 */
internal fun KernelSet.scheduleGemm(
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    transposeA: Boolean,
    b: DoubleArray,
    bOffset: Int,
    ldb: Int,
    transposeB: Boolean,
    depth: Int,
    beta: Double,
    c: DoubleArray,
    cOffset: Int,
    ldc: Int,
    rows: Int,
    columns: Int,
    arrays: BufferPool?,
) {
    if (columns == 1 && rows > 1) {
        scheduleGemv(
            alpha, a, aOffset, lda, if (transposeA) depth else rows, if (transposeA) rows else depth,
            b, bOffset, if (transposeB) ldb else 1,
            beta, c, cOffset, 1, transposeA,
        )
        return
    }
    if (rows == 1 && columns > 1) {
        scheduleGemv(
            alpha, b, bOffset, ldb, if (transposeB) columns else depth, if (transposeB) depth else columns,
            a, aOffset, if (transposeA) 1 else lda,
            beta, c, cOffset, ldc, !transposeB,
        )
        return
    }
    productWindow(
        this, alpha, a, aOffset, lda, transposeA, b, bOffset, ldb, transposeB,
        beta, c, cOffset, ldc, rows, columns, depth, OutputTriangle.Full, arrays,
    )
}

internal fun KernelSet.scheduleGemmt(
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    transposeA: Boolean,
    b: DoubleArray,
    bOffset: Int,
    ldb: Int,
    transposeB: Boolean,
    depth: Int,
    beta: Double,
    c: DoubleArray,
    cOffset: Int,
    ldc: Int,
    rows: Int,
    columns: Int,
    lower: Boolean,
    arrays: BufferPool?,
) {
    productWindow(
        this, alpha, a, aOffset, lda, transposeA, b, bOffset, ldb, transposeB,
        beta, c, cOffset, ldc, rows, columns, depth, selectedTriangle(lower), arrays,
    )
}

internal fun KernelSet.scheduleSymm(
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    order: Int,
    b: DoubleArray,
    bOffset: Int,
    ldb: Int,
    beta: Double,
    c: DoubleArray,
    cOffset: Int,
    ldc: Int,
    rows: Int,
    columns: Int,
    lower: Boolean,
    right: Boolean,
    arrays: BufferPool?,
) {
    scaleRegion(c, cOffset, rows, columns, ldc, beta)
    symmetricProduct(
        this, alpha, a, order, lower, b, ldb, c, ldc,
        rows, columns, right, arrays, aOffset, lda, bOffset, cOffset,
    )
}

internal fun KernelSet.scheduleSyrk(
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    transpose: Boolean,
    depth: Int,
    beta: Double,
    c: DoubleArray,
    cOffset: Int,
    ldc: Int,
    rows: Int,
    columns: Int,
    lower: Boolean,
    arrays: BufferPool?,
) {
    productWindow(
        this, alpha, a, aOffset, lda, transpose, a, aOffset, lda, !transpose,
        beta, c, cOffset, ldc, rows, columns, depth, selectedTriangle(lower), arrays,
    )
}

internal fun KernelSet.scheduleSyr2k(
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    b: DoubleArray,
    bOffset: Int,
    ldb: Int,
    transpose: Boolean,
    depth: Int,
    beta: Double,
    c: DoubleArray,
    cOffset: Int,
    ldc: Int,
    rows: Int,
    columns: Int,
    lower: Boolean,
    arrays: BufferPool?,
) {
    val selected = selectedTriangle(lower)
    productWindow(
        this, alpha, a, aOffset, lda, transpose, b, bOffset, ldb, !transpose,
        beta, c, cOffset, ldc, rows, columns, depth, selected, arrays,
    )
    productWindow(
        this, alpha, b, bOffset, ldb, transpose, a, aOffset, lda, !transpose,
        1.0, c, cOffset, ldc, rows, columns, depth, selected, arrays,
    )
}

internal fun KernelSet.scheduleTriangularMatrix(
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    order: Int,
    lower: Boolean,
    unitDiag: Boolean,
    transpose: Boolean,
    b: DoubleArray,
    bOffset: Int,
    ldb: Int,
    rows: Int,
    columns: Int,
    right: Boolean,
    solve: Boolean,
    arrays: BufferPool?,
) {
    triangularMatrix(
        this, a, order, b, ldb, if (right) rows else columns,
        lower, transpose, unitDiag, right, alpha, solve, arrays, aOffset, lda, bOffset,
    )
}
