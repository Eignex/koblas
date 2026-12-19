@file:Suppress("TooManyFunctions", "LongParameterList")

package com.eignex.koblas

import com.eignex.koblas.internal.storage.BufferPool
import com.eignex.koblas.internal.storage.entryCount
import com.eignex.koblas.internal.storage.requireMatrixWindow
import com.eignex.koblas.internal.storage.requireShape
import com.eignex.koblas.internal.storage.requireVectorWindow

/** Test-only dense vector window bridging existing conformance suites onto the DoubleArray BLAS API. */
internal class DenseVector(
    val values: DoubleArray,
    val offset: Int,
    val size: Int,
    val stride: Int,
) {
    init {
        requireVectorWindow(values.size, offset, size, stride, "vector")
    }

    operator fun get(i: Int): Double = values[offset + i * stride]

    operator fun set(i: Int, v: Double) {
        values[offset + i * stride] = v
    }

    fun toDoubleArray(): DoubleArray = if (stride == 1) {
        values.copyOfRange(offset, offset + size)
    } else {
        DoubleArray(size) { values[offset + it * stride] }
    }

    fun copy(): DenseVector = wrap(toDoubleArray())

    fun view(offset: Int, size: Int, stride: Int = 1): DenseVector {
        requireVectorWindow(this.size, offset, size, stride, "logical vector view")
        val physicalStride = this.stride * stride
        val physicalOffset = this.offset + offset * this.stride
        val origin = if (size == 0) physicalOffset.coerceIn(0, values.size) else physicalOffset
        return DenseVector(values, origin, size, physicalStride)
    }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is DenseVector || size != other.size) return false
        for (i in 0 until size) {
            if (values[offset + i * stride].toBits() != other.values[other.offset + i * other.stride].toBits()) {
                return false
            }
        }
        return true
    }

    override fun hashCode(): Int {
        var h = 1
        for (i in 0 until size) h = 31 * h + values[offset + i * stride].hashCode()
        return h
    }

    companion object {
        fun of(values: DoubleArray): DenseVector = DenseVector(values.copyOf(), 0, values.size, 1)

        fun zero(size: Int): DenseVector {
            requireShape(size >= 0) { "negative size: $size" }
            return DenseVector(DoubleArray(size), 0, size, 1)
        }

        fun wrap(
            values: DoubleArray,
            offset: Int = 0,
            size: Int = values.size - offset,
            stride: Int = 1,
        ): DenseVector = DenseVector(values, offset, size, stride)
    }
}

/** Test-only column-major dense matrix window bridging existing conformance suites onto the DoubleArray BLAS API. */
internal class DenseMatrix(
    val rows: Int,
    val cols: Int,
    val values: DoubleArray,
    val offset: Int = 0,
    val leadingDimension: Int = rows,
) {
    constructor(rows: Int, cols: Int = rows) : this(rows, cols, DoubleArray(entryCount(rows, cols)))

    init {
        requireMatrixWindow(values.size, offset, rows, cols, leadingDimension, "matrix")
    }

    operator fun get(i: Int, j: Int): Double = values[offset + i + j * leadingDimension]

    operator fun set(i: Int, j: Int, v: Double) {
        values[offset + i + j * leadingDimension] = v
    }

    fun view(
        rowOffset: Int = 0,
        columnOffset: Int = 0,
        rows: Int = this.rows - rowOffset,
        cols: Int = this.cols - columnOffset,
    ): DenseMatrix {
        val origin = if (rows == 0 || cols == 0) offset else offset + rowOffset + columnOffset * leadingDimension
        return DenseMatrix(rows, cols, values, origin, leadingDimension)
    }

    fun columnView(column: Int): DenseVector {
        val origin = if (rows == 0) offset else offset + column * leadingDimension
        return DenseVector.wrap(values, origin, rows)
    }

    fun copy(): DenseMatrix {
        val out = DoubleArray(entryCount(rows, cols))
        for (j in 0 until cols) {
            val src = offset + j * leadingDimension
            values.copyInto(out, j * rows, src, src + rows)
        }
        return DenseMatrix(rows, cols, out)
    }

    fun transpose(): DenseMatrix {
        val out = DoubleArray(entryCount(cols, rows))
        for (j in 0 until cols) {
            val base = offset + j * leadingDimension
            for (i in 0 until rows) out[j + i * cols] = values[base + i]
        }
        return DenseMatrix(cols, rows, out)
    }

    fun toArray(): Array<DoubleArray> = Array(rows) { i ->
        DoubleArray(cols) { j -> values[offset + i + j * leadingDimension] }
    }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is DenseMatrix || rows != other.rows || cols != other.cols) return false
        for (j in 0 until cols) {
            for (i in 0 until rows) {
                if (this[i, j].toBits() != other[i, j].toBits()) return false
            }
        }
        return true
    }

    override fun hashCode(): Int {
        var h = 1
        for (j in 0 until cols) {
            for (i in 0 until rows) h = 31 * h + this[i, j].hashCode()
        }
        return (rows * 31 + cols) * 31 + h
    }

    companion object {
        fun ofRows(rows: Array<DoubleArray>): DenseMatrix {
            val r = rows.size
            val c = if (r == 0) 0 else rows[0].size
            val flat = DoubleArray(entryCount(r, c))
            for (i in 0 until r) {
                for (j in 0 until c) flat[i + j * r] = rows[i][j]
            }
            return DenseMatrix(r, c, flat)
        }

        fun zero(rows: Int, cols: Int = rows): DenseMatrix = DenseMatrix(rows, cols)

        fun diagonal(size: Int, diagonal: Double = 1.0): DenseMatrix {
            val m = DenseMatrix(size, size)
            for (i in 0 until size) m[i, i] = diagonal
            return m
        }

        fun wrap(
            rows: Int,
            cols: Int,
            values: DoubleArray,
            offset: Int = 0,
            leadingDimension: Int = rows,
        ): DenseMatrix = DenseMatrix(rows, cols, values, offset, leadingDimension)
    }
}

// Test-only forwarding bridges so dense conformance suites exercise the DoubleArray BLAS API directly.

internal fun KoblasEngine.dot(a: DenseVector, b: DenseVector): Double {
    requireShape(a.size == b.size) { "dot: sizes differ, ${a.size} and ${b.size}" }
    return dot(a.size, a.values, b.values, a.offset, a.stride, b.offset, b.stride)
}

internal fun KoblasEngine.copy(a: DenseVector, b: DenseVector) {
    requireShape(a.size == b.size) { "copy: sizes differ, ${a.size} and ${b.size}" }
    copy(a.size, a.values, b.values, a.offset, a.stride, b.offset, b.stride)
}

internal fun KoblasEngine.axpy(alpha: Double, x: DenseVector, y: DenseVector) {
    requireShape(x.size == y.size) { "axpy: sizes differ, ${x.size} and ${y.size}" }
    axpy(x.size, alpha, x.values, y.values, x.offset, x.stride, y.offset, y.stride)
}

internal fun KoblasEngine.scale(v: DenseVector, alpha: Double) =
    scale(v.size, alpha, v.values, v.offset, v.stride)

internal fun KoblasEngine.nrm2(v: DenseVector): Double =
    nrm2(v.size, v.values, v.offset, v.stride)

internal fun KoblasEngine.asum(v: DenseVector): Double =
    asum(v.size, v.values, v.offset, v.stride)

internal fun KoblasEngine.sum(v: DenseVector): Double =
    sum(v.size, v.values, v.offset, v.stride)

internal fun KoblasEngine.iamax(v: DenseVector): Int =
    iamax(v.size, v.values, v.offset, v.stride)

internal fun KoblasEngine.rot(x: DenseVector, y: DenseVector, c: Double, s: Double) {
    requireShape(x.size == y.size) { "rot: sizes differ, ${x.size} and ${y.size}" }
    rot(x.size, x.values, y.values, c, s, x.offset, x.stride, y.offset, y.stride)
}

internal fun KoblasEngine.swap(a: DenseVector, b: DenseVector) {
    requireShape(a.size == b.size) { "swap: sizes differ, ${a.size} and ${b.size}" }
    swap(a.size, a.values, b.values, a.offset, a.stride, b.offset, b.stride)
}

internal fun KoblasEngine.gemv(
    alpha: Double,
    a: DenseMatrix,
    x: DenseVector,
    beta: Double,
    y: DenseVector,
    transpose: Boolean = false,
) {
    val expectedX = if (transpose) a.rows else a.cols
    val expectedY = if (transpose) a.cols else a.rows
    requireShape(x.size == expectedX && y.size == expectedY) {
        "gemv: ${a.rows}x${a.cols} with transpose=$transpose needs x=$expectedX and y=$expectedY"
    }
    gemv(
        a.rows, a.cols, alpha, a.values, x.values, beta, y.values,
        transpose = transpose, aOffset = a.offset, lda = a.leadingDimension,
        xOffset = x.offset, xStride = x.stride, yOffset = y.offset, yStride = y.stride,
    )
}

internal fun KoblasEngine.symv(
    alpha: Double,
    a: DenseMatrix,
    x: DenseVector,
    beta: Double,
    y: DenseVector,
    lower: Boolean = true,
) {
    requireShape(a.rows == a.cols && x.size == a.rows && y.size == a.rows) {
        "symv: shape mismatch"
    }
    symv(
        a.rows, alpha, a.values, x.values, beta, y.values,
        lower = lower, aOffset = a.offset, lda = a.leadingDimension,
        xOffset = x.offset, xStride = x.stride, yOffset = y.offset, yStride = y.stride,
    )
}

internal fun KoblasEngine.ger(alpha: Double, x: DenseVector, y: DenseVector, a: DenseMatrix) {
    requireShape(x.size == a.rows && y.size == a.cols) { "ger: shape mismatch" }
    ger(
        a.rows, a.cols, alpha, x.values, y.values, a.values,
        xOffset = x.offset, xStride = x.stride, yOffset = y.offset, yStride = y.stride,
        aOffset = a.offset, lda = a.leadingDimension,
    )
}

internal fun KoblasEngine.syr(alpha: Double, x: DenseVector, a: DenseMatrix, lower: Boolean = true) {
    requireShape(a.rows == a.cols && x.size == a.rows) { "syr: shape mismatch" }
    syr(
        a.rows, alpha, x.values, a.values, lower = lower,
        xOffset = x.offset, xStride = x.stride, aOffset = a.offset, lda = a.leadingDimension,
    )
}

internal fun KoblasEngine.syr2(alpha: Double, x: DenseVector, y: DenseVector, a: DenseMatrix, lower: Boolean = true) {
    requireShape(a.rows == a.cols && x.size == a.rows && y.size == a.rows) { "syr2: shape mismatch" }
    syr2(
        a.rows, alpha, x.values, y.values, a.values, lower = lower,
        xOffset = x.offset, xStride = x.stride, yOffset = y.offset, yStride = y.stride,
        aOffset = a.offset, lda = a.leadingDimension,
    )
}

internal fun KoblasEngine.trsv(
    a: DenseMatrix,
    x: DenseVector,
    lower: Boolean,
    transpose: Boolean = false,
    unitDiag: Boolean = false,
) {
    requireShape(a.rows == a.cols && x.size == a.rows) { "trsv: shape mismatch" }
    trsv(
        a.rows, a.values, x.values, lower = lower, transpose = transpose, unitDiag = unitDiag,
        aOffset = a.offset, lda = a.leadingDimension, xOffset = x.offset, xStride = x.stride,
    )
}

internal fun KoblasEngine.trmv(
    a: DenseMatrix,
    x: DenseVector,
    lower: Boolean,
    transpose: Boolean = false,
    unitDiag: Boolean = false,
) {
    requireShape(a.rows == a.cols && x.size == a.rows) { "trmv: shape mismatch" }
    trmv(
        a.rows, a.values, x.values, lower = lower, transpose = transpose, unitDiag = unitDiag,
        aOffset = a.offset, lda = a.leadingDimension, xOffset = x.offset, xStride = x.stride,
    )
}

internal fun KoblasEngine.gemm(
    alpha: Double,
    a: DenseMatrix,
    transposeA: Boolean,
    b: DenseMatrix,
    transposeB: Boolean,
    beta: Double,
    c: DenseMatrix,
) {
    val m = if (transposeA) a.cols else a.rows
    val k = if (transposeA) a.rows else a.cols
    val kb = if (transposeB) b.cols else b.rows
    val n = if (transposeB) b.rows else b.cols
    requireShape(k == kb && c.rows == m && c.cols == n) { "gemm: shape mismatch" }
    gemm(
        m, n, k, alpha, a.values, transposeA, b.values, transposeB, beta, c.values,
        aOffset = a.offset, lda = a.leadingDimension,
        bOffset = b.offset, ldb = b.leadingDimension,
        cOffset = c.offset, ldc = c.leadingDimension,
    )
}

internal fun KoblasEngine.gemmt(
    alpha: Double,
    a: DenseMatrix,
    transposeA: Boolean,
    b: DenseMatrix,
    transposeB: Boolean,
    beta: Double,
    c: DenseMatrix,
    lower: Boolean = true,
) {
    val m = if (transposeA) a.cols else a.rows
    val k = if (transposeA) a.rows else a.cols
    val kb = if (transposeB) b.cols else b.rows
    val n = if (transposeB) b.rows else b.cols
    requireShape(k == kb && m == n && c.rows == n && c.cols == n) { "gemmt: shape mismatch" }
    gemmt(
        n, k, alpha, a.values, transposeA, b.values, transposeB, beta, c.values,
        lower = lower,
        aOffset = a.offset, lda = a.leadingDimension,
        bOffset = b.offset, ldb = b.leadingDimension,
        cOffset = c.offset, ldc = c.leadingDimension,
    )
}

internal fun KoblasEngine.symm(
    alpha: Double,
    a: DenseMatrix,
    b: DenseMatrix,
    beta: Double,
    c: DenseMatrix,
    lower: Boolean = true,
    right: Boolean = false,
) {
    val order = if (right) c.cols else c.rows
    requireShape(a.rows == a.cols && a.rows == order && b.rows == c.rows && b.cols == c.cols) {
        "symm: shape mismatch"
    }
    symm(
        c.rows, c.cols, alpha, a.values, b.values, beta, c.values,
        lower = lower, right = right,
        aOffset = a.offset, lda = a.leadingDimension,
        bOffset = b.offset, ldb = b.leadingDimension,
        cOffset = c.offset, ldc = c.leadingDimension,
    )
}

internal fun KoblasEngine.syrk(
    alpha: Double,
    a: DenseMatrix,
    transpose: Boolean,
    beta: Double,
    c: DenseMatrix,
    lower: Boolean = true,
) {
    val n = if (transpose) a.cols else a.rows
    val k = if (transpose) a.rows else a.cols
    requireShape(c.rows == n && c.cols == n) { "syrk: shape mismatch" }
    syrk(
        n, k, alpha, a.values, transpose, beta, c.values,
        lower = lower, aOffset = a.offset, lda = a.leadingDimension,
        cOffset = c.offset, ldc = c.leadingDimension,
    )
}

internal fun KoblasEngine.syr2k(
    alpha: Double,
    a: DenseMatrix,
    b: DenseMatrix,
    transpose: Boolean,
    beta: Double,
    c: DenseMatrix,
    lower: Boolean = true,
) {
    val n = if (transpose) a.cols else a.rows
    val k = if (transpose) a.rows else a.cols
    requireShape(a.rows == b.rows && a.cols == b.cols && c.rows == n && c.cols == n) { "syr2k: shape mismatch" }
    syr2k(
        n, k, alpha, a.values, b.values, transpose, beta, c.values,
        lower = lower,
        aOffset = a.offset, lda = a.leadingDimension,
        bOffset = b.offset, ldb = b.leadingDimension,
        cOffset = c.offset, ldc = c.leadingDimension,
    )
}

internal fun KoblasEngine.trsm(
    a: DenseMatrix,
    b: DenseMatrix,
    lower: Boolean,
    transpose: Boolean = false,
    unitDiag: Boolean = false,
    right: Boolean = false,
    alpha: Double = 1.0,
) {
    val order = if (right) b.cols else b.rows
    requireShape(a.rows == a.cols && a.rows == order) { "trsm: shape mismatch" }
    trsm(
        b.rows, b.cols, a.values, b.values, lower = lower, transpose = transpose, unitDiag = unitDiag,
        right = right, alpha = alpha,
        aOffset = a.offset, lda = a.leadingDimension, bOffset = b.offset, ldb = b.leadingDimension,
    )
}

internal fun KoblasEngine.trmm(
    a: DenseMatrix,
    b: DenseMatrix,
    lower: Boolean,
    transpose: Boolean = false,
    unitDiag: Boolean = false,
    right: Boolean = false,
    alpha: Double = 1.0,
) {
    val order = if (right) b.cols else b.rows
    requireShape(a.rows == a.cols && a.rows == order) { "trmm: shape mismatch" }
    trmm(
        b.rows, b.cols, a.values, b.values, lower = lower, transpose = transpose, unitDiag = unitDiag,
        right = right, alpha = alpha,
        aOffset = a.offset, lda = a.leadingDimension, bOffset = b.offset, ldb = b.leadingDimension,
    )
}

internal typealias Scratch = BufferPool
