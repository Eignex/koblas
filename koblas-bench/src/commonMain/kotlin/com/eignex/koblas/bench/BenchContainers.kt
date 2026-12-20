package com.eignex.koblas.bench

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
}
