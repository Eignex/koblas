package com.eignex.koblas.bench

import com.eignex.koblas.*
import com.eignex.koblas.internal.storage.entryCount

/** An addressed product, including reset and checks over every borrowed backing-buffer entry. */
internal fun borrowedProductWork(case: BenchCase, engine: KoblasEngine): CaseWork {
    val (rows, columns, depth) = case.dimensions
    val ta = case.flag("transA")
    val tb = case.flag("transB")
    val alpha = 0.875
    val beta = -0.25
    val sourceA = Fixtures.matrix(if (ta) depth else rows, if (ta) rows else depth, 1)
    val sourceB = Fixtures.matrix(if (tb) columns else depth, if (tb) depth else columns, 2)
    val initialC = Fixtures.matrix(rows, columns, 3)
    fun borrow(source: DenseMatrix): DenseMatrix {
        val parentRows = source.rows + 3
        val parentColumns = source.cols + 2
        val parent = DenseMatrix(parentRows, parentColumns,
            DoubleArray(entryCount(parentRows, parentColumns)) { -77.0 })
        val region = parent.view(1, 1, source.rows, source.cols)
        for (j in 0 until source.cols) for (i in 0 until source.rows) region[i, j] = source[i, j]
        return region
    }
    val a = borrow(sourceA)
    val b = borrow(sourceB)
    val c = borrow(initialC)
    val original = c.values.copyOf()
    val expected = original.copyOf()
    val result = DenseReference.gemm(alpha, sourceA, ta, sourceB, tb, beta, initialC)
    for (j in 0 until columns) {
        for (i in 0 until rows) {
            expected[c.offset + i + j * c.leadingDimension] = result[i + j * rows]
        }
    }
    return level23(engine, case, expected, c.values) {
        original.copyInto(c.values)
        engine.gemm(
            rows, columns, depth, alpha, a.values, ta, b.values, tb, beta, c.values,
            aOffset = a.offset, lda = a.leadingDimension, bOffset = b.offset, ldb = b.leadingDimension,
            cOffset = c.offset, ldc = c.leadingDimension,
        )
        c[0, 0]
    }
}
