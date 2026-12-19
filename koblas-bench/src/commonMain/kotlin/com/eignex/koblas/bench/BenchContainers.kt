@file:Suppress("TooManyFunctions", "LongParameterList")

package com.eignex.koblas.bench

import com.eignex.koblas.KoblasEngine

/** Benchmark-internal strided vector descriptor over a [DoubleArray]. */
internal class DenseVector(
    val values: DoubleArray,
    val offset: Int = 0,
    val size: Int = values.size - offset,
    val stride: Int = 1,
) {
    operator fun get(i: Int): Double = values[offset + i * stride]

    operator fun set(i: Int, v: Double) {
        values[offset + i * stride] = v
    }

    companion object {
        fun wrap(values: DoubleArray, offset: Int = 0, size: Int = values.size - offset, stride: Int = 1): DenseVector =
            DenseVector(values, offset, size, stride)
    }
}

/** Benchmark-internal column-major matrix window over a [DoubleArray]. */
internal class DenseMatrix(
    val rows: Int,
    val cols: Int,
    val values: DoubleArray,
    val offset: Int = 0,
    val leadingDimension: Int = rows,
) {
    operator fun get(i: Int, j: Int): Double = values[offset + i + j * leadingDimension]

    operator fun set(i: Int, j: Int, v: Double) {
        values[offset + i + j * leadingDimension] = v
    }

    fun view(rowOffset: Int, columnOffset: Int, rows: Int, cols: Int): DenseMatrix =
        DenseMatrix(rows, cols, values, offset + rowOffset + columnOffset * leadingDimension, leadingDimension)

    companion object {
        fun wrap(
            rows: Int,
            cols: Int,
            values: DoubleArray,
            offset: Int = 0,
            leadingDimension: Int = rows,
        ): DenseMatrix = DenseMatrix(rows, cols, values, offset, leadingDimension)
    }
}

internal fun KoblasEngine.gemv(
    alpha: Double,
    a: DenseMatrix,
    x: DenseVector,
    beta: Double,
    y: DenseVector,
    transpose: Boolean = false,
) = gemv(
    a.rows, a.cols, alpha, a.values, x.values, beta, y.values,
    transpose = transpose, aOffset = a.offset, lda = a.leadingDimension,
    xOffset = x.offset, xStride = x.stride, yOffset = y.offset, yStride = y.stride,
)

internal fun KoblasEngine.symv(
    alpha: Double,
    a: DenseMatrix,
    x: DenseVector,
    beta: Double,
    y: DenseVector,
    lower: Boolean = true,
) = symv(
    a.rows, alpha, a.values, x.values, beta, y.values,
    lower = lower, aOffset = a.offset, lda = a.leadingDimension,
    xOffset = x.offset, xStride = x.stride, yOffset = y.offset, yStride = y.stride,
)

internal fun KoblasEngine.ger(alpha: Double, x: DenseVector, y: DenseVector, a: DenseMatrix) = ger(
    a.rows, a.cols, alpha, x.values, y.values, a.values,
    xOffset = x.offset, xStride = x.stride, yOffset = y.offset, yStride = y.stride,
    aOffset = a.offset, lda = a.leadingDimension,
)

internal fun KoblasEngine.syr(alpha: Double, x: DenseVector, a: DenseMatrix, lower: Boolean = true) = syr(
    a.rows, alpha, x.values, a.values, lower = lower,
    xOffset = x.offset, xStride = x.stride, aOffset = a.offset, lda = a.leadingDimension,
)

internal fun KoblasEngine.syr2(alpha: Double, x: DenseVector, y: DenseVector, a: DenseMatrix, lower: Boolean = true) =
    syr2(
        a.rows, alpha, x.values, y.values, a.values, lower = lower,
        xOffset = x.offset, xStride = x.stride, yOffset = y.offset, yStride = y.stride,
        aOffset = a.offset, lda = a.leadingDimension,
    )

internal fun KoblasEngine.trsv(
    a: DenseMatrix,
    x: DenseVector,
    lower: Boolean,
    transpose: Boolean = false,
    unitDiag: Boolean = false,
) = trsv(
    a.rows, a.values, x.values, lower = lower, transpose = transpose, unitDiag = unitDiag,
    aOffset = a.offset, lda = a.leadingDimension, xOffset = x.offset, xStride = x.stride,
)

internal fun KoblasEngine.trmv(
    a: DenseMatrix,
    x: DenseVector,
    lower: Boolean,
    transpose: Boolean = false,
    unitDiag: Boolean = false,
) = trmv(
    a.rows, a.values, x.values, lower = lower, transpose = transpose, unitDiag = unitDiag,
    aOffset = a.offset, lda = a.leadingDimension, xOffset = x.offset, xStride = x.stride,
)

internal fun KoblasEngine.gemm(
    alpha: Double,
    a: DenseMatrix,
    transposeA: Boolean,
    b: DenseMatrix,
    transposeB: Boolean,
    beta: Double,
    c: DenseMatrix,
) = gemm(
    c.rows, c.cols, if (transposeA) a.rows else a.cols,
    alpha, a.values, transposeA, b.values, transposeB, beta, c.values,
    aOffset = a.offset, lda = a.leadingDimension,
    bOffset = b.offset, ldb = b.leadingDimension,
    cOffset = c.offset, ldc = c.leadingDimension,
)

internal fun KoblasEngine.gemmt(
    alpha: Double,
    a: DenseMatrix,
    transposeA: Boolean,
    b: DenseMatrix,
    transposeB: Boolean,
    beta: Double,
    c: DenseMatrix,
    lower: Boolean = true,
) = gemmt(
    c.rows, if (transposeA) a.rows else a.cols,
    alpha, a.values, transposeA, b.values, transposeB, beta, c.values,
    lower = lower,
    aOffset = a.offset, lda = a.leadingDimension,
    bOffset = b.offset, ldb = b.leadingDimension,
    cOffset = c.offset, ldc = c.leadingDimension,
)

internal fun KoblasEngine.symm(
    alpha: Double,
    a: DenseMatrix,
    b: DenseMatrix,
    beta: Double,
    c: DenseMatrix,
    lower: Boolean = true,
    right: Boolean = false,
) = symm(
    c.rows, c.cols, alpha, a.values, b.values, beta, c.values,
    lower = lower, right = right,
    aOffset = a.offset, lda = a.leadingDimension,
    bOffset = b.offset, ldb = b.leadingDimension,
    cOffset = c.offset, ldc = c.leadingDimension,
)

internal fun KoblasEngine.syrk(
    alpha: Double,
    a: DenseMatrix,
    transpose: Boolean,
    beta: Double,
    c: DenseMatrix,
    lower: Boolean = true,
) = syrk(
    c.rows, if (transpose) a.rows else a.cols,
    alpha, a.values, transpose, beta, c.values,
    lower = lower,
    aOffset = a.offset, lda = a.leadingDimension,
    cOffset = c.offset, ldc = c.leadingDimension,
)

internal fun KoblasEngine.syr2k(
    alpha: Double,
    a: DenseMatrix,
    b: DenseMatrix,
    transpose: Boolean,
    beta: Double,
    c: DenseMatrix,
    lower: Boolean = true,
) = syr2k(
    c.rows, if (transpose) a.rows else a.cols,
    alpha, a.values, b.values, transpose, beta, c.values,
    lower = lower,
    aOffset = a.offset, lda = a.leadingDimension,
    bOffset = b.offset, ldb = b.leadingDimension,
    cOffset = c.offset, ldc = c.leadingDimension,
)

internal fun KoblasEngine.trsm(
    a: DenseMatrix,
    b: DenseMatrix,
    lower: Boolean,
    transpose: Boolean = false,
    unitDiag: Boolean = false,
    right: Boolean = false,
    alpha: Double = 1.0,
) = trsm(
    b.rows, b.cols, a.values, b.values,
    lower = lower, transpose = transpose, unitDiag = unitDiag, right = right, alpha = alpha,
    aOffset = a.offset, lda = a.leadingDimension, bOffset = b.offset, ldb = b.leadingDimension,
)

internal fun KoblasEngine.trmm(
    a: DenseMatrix,
    b: DenseMatrix,
    lower: Boolean,
    transpose: Boolean = false,
    unitDiag: Boolean = false,
    right: Boolean = false,
    alpha: Double = 1.0,
) = trmm(
    b.rows, b.cols, a.values, b.values,
    lower = lower, transpose = transpose, unitDiag = unitDiag, right = right, alpha = alpha,
    aOffset = a.offset, lda = a.leadingDimension, bOffset = b.offset, ldb = b.leadingDimension,
)
