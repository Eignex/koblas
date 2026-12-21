package com.eignex.koblas.internal.storage

internal fun requireVectorWindow(
    bufferSize: Int,
    offset: Int,
    count: Int,
    stride: Int,
    what: String,
) {
    if (stride == 1 && count >= 0 && offset >= 0 && count <= bufferSize - offset) return
    requireVectorWindowSlow(bufferSize, offset, count, stride, what)
}

private fun requireVectorWindowSlow(
    bufferSize: Int,
    offset: Int,
    count: Int,
    stride: Int,
    what: String,
) {
    require(count >= 0) { "$what: negative length $count" }
    require(stride != 0) { "$what: stride must not be zero" }
    require(offset in 0..bufferSize) { "$what: offset $offset outside [0, $bufferSize]" }
    if (count == 0) return
    val last = offset.toLong() + (count - 1).toLong() * stride
    val first = minOf(offset.toLong(), last)
    val end = maxOf(offset.toLong(), last)
    require(first >= 0 && end < bufferSize) {
        "$what: $count entries from $offset with stride $stride address [$first, $end] outside length $bufferSize"
    }
}

internal fun requireContiguousVector(bufferSize: Int, count: Int, what: String) {
    if (count in 0..bufferSize) return
    require(count >= 0) { "$what: negative length $count" }
    throw IllegalArgumentException("$what: $count entries from 0 with stride 1 exceed length $bufferSize")
}

@Suppress("LongParameterList")
internal fun requireMatrixWindow(
    bufferSize: Int,
    offset: Int,
    rows: Int,
    cols: Int,
    lda: Int,
    what: String,
) {
    if (rows >= 0 && cols >= 0 && offset >= 0 && offset <= bufferSize && lda >= rows &&
        (rows == 0 || cols == 0 || offset.toLong() + (cols - 1).toLong() * lda + rows <= bufferSize)
    ) {
        return
    }
    requireMatrixWindowSlow(bufferSize, offset, rows, cols, lda, what)
}

@Suppress("LongParameterList")
private fun requireMatrixWindowSlow(
    bufferSize: Int,
    offset: Int,
    rows: Int,
    cols: Int,
    lda: Int,
    what: String,
) {
    requireNonNegativeShape(rows, cols)
    require(offset in 0..bufferSize) { "$what: offset $offset outside [0, $bufferSize]" }
    require(lda >= rows) { "$what: leading dimension $lda must be at least row count $rows" }
    if (rows == 0 || cols == 0) return
    val end = offset.toLong() + (cols - 1).toLong() * lda + rows
    require(end <= bufferSize) {
        "$what: ${rows}x$cols window at offset $offset with lda=$lda exceeds buffer length $bufferSize"
    }
}

internal fun entryCount(rows: Int, cols: Int): Int {
    requireNonNegativeShape(rows, cols)
    val count = rows.toLong() * cols
    require(count <= Int.MAX_VALUE) {
        "shape ${rows}x$cols needs $count entries, more than one array can hold"
    }
    return count.toInt()
}

internal fun requireNonNegativeShape(rows: Int, cols: Int) {
    require(rows >= 0 && cols >= 0) { "negative shape: ${rows}x$cols" }
}
