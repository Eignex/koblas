@file:Suppress("LongParameterList") // Independent windows and extents.

package com.eignex.koblas.internal.operations

import com.eignex.koblas.internal.kernels.scalar.ScalarVectorKernels
import com.eignex.koblas.internal.storage.*

/** Shared GEMV/SYMV preparation supplies stable primitive matrix and vector windows to either backend. */
internal inline fun prepareMatrixVector(
    m: Int,
    n: Int,
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    transpose: Boolean,
    x: DoubleArray,
    xOffset: Int,
    xStride: Int,
    beta: Double,
    y: DoubleArray,
    yOffset: Int,
    yStride: Int,
    lower: Boolean?,
    what: String,
    body: (DoubleArray, Int, Int, DoubleArray, Int, Int) -> Unit,
) {
    val xSize = if (transpose) m else n
    val ySize = if (transpose) n else m
    requireMatrixWindow(a.size, aOffset, m, n, lda, what, "A")
    requireVectorWindow(x.size, xOffset, xSize, xStride, what, "x")
    requireVectorWindow(y.size, yOffset, ySize, yStride, what, "y")
    if (ySize == 0) return
    if (alpha == 0.0 || xSize == 0) {
        applyBeta(y, yOffset, ySize, beta, yStride)
        return
    }
    stagedRegionAgainst(a, aOffset, m, n, lda, y, yOffset, ySize, yStride, lower = lower) { av, ao, ald ->
        val xAliased = windowsOverlap(x, xOffset, xSize, xStride, y, yOffset, ySize, yStride)
        stagedWindow(x, xOffset, xSize, xStride, xAliased) { xv, xo, xs ->
            body(av, ao, ald, xv, xo, xs)
        }
    }
}

/** Shared GER/SYR/SYR2 preparation snapshots identical vector mappings once. */
internal inline fun prepareRankUpdate(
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
    what: String,
    body: (DoubleArray, Int, Int, DoubleArray, Int, Int) -> Unit,
) {
    requireMatrixWindow(a.size, aOffset, m, n, lda, what, "A")
    requireVectorWindow(x.size, xOffset, m, xStride, what, "x")
    requireVectorWindow(y.size, yOffset, n, yStride, what, "y")
    if (alpha == 0.0 || m == 0 || n == 0) return
    stagedWindows(
        x, xOffset, m, xStride, regionWindowOverlap(a, aOffset, m, n, lda, x, xOffset, m, xStride),
        y, yOffset, n, yStride, regionWindowOverlap(a, aOffset, m, n, lda, y, yOffset, n, yStride),
        body,
    )
}

/**
 * `op(T) * x = b` or `x = op(T) * x` in place. The substitution overwrites `x` as it goes, so a triangle
 * sharing that storage is snapshotted first.
 */
internal inline fun prepareTriangularVector(
    n: Int,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    x: DoubleArray,
    xOffset: Int,
    xStride: Int,
    lower: Boolean,
    unitDiag: Boolean,
    what: String,
    body: (DoubleArray, Int, Int) -> Unit,
) {
    requireMatrixWindow(a.size, aOffset, n, n, lda, what, "A")
    requireVectorWindow(x.size, xOffset, n, xStride, what, "x")
    if (n == 0) return
    stagedRegionAgainst(
        a, aOffset, n, n, lda, x, xOffset, n, xStride, lower = lower, unitDiag = unitDiag, block = body,
    )
}

/** Products settle no-read multipliers before lending snapshots; identical regions share one loan. */
internal inline fun prepareProduct(
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    aRows: Int,
    aCols: Int,
    lda: Int,
    b: DoubleArray,
    bOffset: Int,
    bRows: Int,
    bCols: Int,
    ldb: Int,
    beta: Double,
    c: DoubleArray,
    cOffset: Int,
    cRows: Int,
    cCols: Int,
    ldc: Int,
    depth: Int,
    selected: Boolean?,
    aTriangle: Boolean?,
    arrays: BufferPool?,
    body: (DoubleArray, Int, Int, DoubleArray, Int, Int) -> Unit,
) {
    if (cRows == 0 || cCols == 0) return
    if (alpha == 0.0 || depth == 0) {
        scaleRegion(c, cOffset, cRows, cCols, ldc, beta, selected)
        return
    }
    // A shared snapshot must also cover the full B operand of a symmetric product.
    val shared = sameRegion(a, aOffset, aRows, aCols, lda, b, bOffset, bRows, bCols, ldb)
    stagedRegion(
        arrays, a, aOffset, aRows, aCols, lda, c, cOffset, cRows, cCols, ldc, lower = if (shared) null else aTriangle,
    ) { av, ao, ald ->
        if (shared) {
            body(av, ao, ald, av, ao, ald)
        } else {
            stagedRegion(arrays, b, bOffset, bRows, bCols, ldb, c, cOffset, cRows, cCols, ldc) { bv, bo, bld ->
                body(av, ao, ald, bv, bo, bld)
            }
        }
    }
}

/** Stage triangular coefficients before scaling aliased right-hand sides can change them. */
internal inline fun prepareTriangularMatrix(
    a: DoubleArray,
    aOffset: Int,
    order: Int,
    lda: Int,
    b: DoubleArray,
    bOffset: Int,
    m: Int,
    n: Int,
    ldb: Int,
    lower: Boolean,
    unitDiag: Boolean,
    alpha: Double,
    what: String,
    arrays: BufferPool?,
    body: (DoubleArray, Int, Int) -> Unit,
) {
    requireMatrixWindow(a.size, aOffset, order, order, lda, what, "A")
    requireMatrixWindow(b.size, bOffset, m, n, ldb, what, "B")
    if (alpha == 0.0) {
        scaleRegion(b, bOffset, m, n, ldb, 0.0)
        return
    }
    if (m == 0 || n == 0) return
    stagedRegion(
        arrays, a, aOffset, order, order, lda, b, bOffset, m, n, ldb,
        lower = lower, unitDiag = unitDiag, block = body,
    )
}

/** Scales a primitive destination window after its geometry was validated at entry. */
internal fun scaleRegion(
    a: DoubleArray,
    offset: Int,
    rows: Int,
    columns: Int,
    lda: Int,
    beta: Double,
    lower: Boolean? = null,
) {
    if (beta == 1.0 || rows == 0 || columns == 0) return
    if (lower == null && lda == rows) {
        applyBeta(a, offset, rows * columns, beta)
        return
    }
    for (j in 0 until columns) {
        val first = selectedRowStart(j, rows, lower)
        val last = selectedRowEnd(j, rows, lower)
        applyBeta(a, offset + first + j * lda, last - first, beta)
    }
}

/** `v = beta * v` over the [len] entries from [off], honoring the `beta == 0` overwrite convention. */
internal fun applyBeta(v: DoubleArray, off: Int, len: Int, beta: Double, stride: Int = 1) {
    when {
        beta == 0.0 -> if (stride == 1) {
            v.fill(0.0, off, off + len)
        } else {
            for (i in 0 until len) v[off + i * stride] = 0.0
        }

        beta != 1.0 -> ScalarVectorKernels.scale(v, off, beta, len, stride)
    }
}
