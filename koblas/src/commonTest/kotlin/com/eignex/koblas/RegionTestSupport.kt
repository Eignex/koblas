package com.eignex.koblas

import kotlin.test.assertEquals

internal fun contiguousCopy(a: DenseMatrix): DenseMatrix = DenseMatrix.wrap(
    a.rows,
    a.cols,
    DoubleArray(a.rows * a.cols) { a[it % a.rows, it / a.rows] },
)

internal fun assertRegionAgreesWithReference(
    expected: DenseMatrix,
    actual: DenseMatrix,
    before: DoubleArray,
    context: String = "region",
) {
    val full = before.copyOf()
    val addressed = BooleanArray(full.size)
    for (j in 0 until actual.cols) {
        for (i in 0 until actual.rows) {
            val index = actual.offset + i + j * actual.leadingDimension
            full[index] = expected[i, j]
            addressed[index] = true
        }
    }
    for (index in full.indices) {
        if (!addressed[index] || full[index].isNaN()) {
            assertEquals(full[index], actual.values[index], "$context backing index $index")
        } else {
            assertClose(full[index], actual.values[index], "$context backing index $index")
        }
    }
}
