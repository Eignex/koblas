package com.eignex.koblas.internal.storage

import com.eignex.koblas.*

/**
 * A vector window of [count] entries from [offset], [stride] apart, which a routine reads or writes as
 * `values[offset + i * stride]`. Both ends are checked, so a negative stride is accepted when it stays inside.
 */
internal fun requireVectorWindow(
    bufferSize: Int,
    offset: Int,
    count: Int,
    stride: Int,
    what: String,
    operand: String = "",
) {
    requireShape(count >= 0) { "${windowLabel(what, operand)}: negative length $count" }
    require(stride != 0) { "${windowLabel(what, operand)}: stride must not be zero" }
    requireShape(offset in 0..bufferSize) { "${windowLabel(what, operand)}: offset $offset outside [0, $bufferSize]" }
    if (count == 0) return
    val last = offset.toLong() + (count - 1).toLong() * stride
    val first = minOf(offset.toLong(), last)
    val end = maxOf(offset.toLong(), last)
    requireShape(first >= 0 && end < bufferSize) {
        "${windowLabel(what, operand)}: $count entries from $offset with stride $stride " +
            "address [$first, $end] outside length $bufferSize"
    }
}

/** Validates a column-major matrix window of [rows] x [cols] starting at [offset] with spacing [lda]. */
@Suppress("LongParameterList")
internal fun requireMatrixWindow(
    bufferSize: Int,
    offset: Int,
    rows: Int,
    cols: Int,
    lda: Int,
    what: String,
    operand: String = "",
) {
    requireNonNegativeShape(rows, cols)
    requireShape(offset in 0..bufferSize) { "${windowLabel(what, operand)}: offset $offset outside [0, $bufferSize]" }
    requireShape(lda >= rows) {
        "${windowLabel(what, operand)}: leading dimension $lda must be at least row count $rows"
    }
    if (rows == 0 || cols == 0) return
    val end = offset.toLong() + (cols - 1).toLong() * lda + rows
    requireShape(end <= bufferSize) {
        "${windowLabel(what, operand)}: ${rows}x$cols window at offset $offset with lda=$lda " +
            "exceeds buffer length $bufferSize"
    }
}

private fun windowLabel(what: String, operand: String): String = if (operand.isEmpty()) what else "$what $operand"

/** Entry count for a matrix shape, validated so negative or overflowing extents report a shape error. */
internal fun entryCount(rows: Int, cols: Int): Int {
    requireNonNegativeShape(rows, cols)
    val count = rows.toLong() * cols
    requireShape(count <= Int.MAX_VALUE) {
        "shape ${rows}x$cols needs $count entries, more than one array can hold"
    }
    return count.toInt()
}

/** `require` for a shape check, throwing [DimensionMismatch] instead of a bare `IllegalArgumentException`. */
internal inline fun requireShape(condition: Boolean, message: () -> String) {
    if (!condition) throw DimensionMismatch(message())
}

/** Rejects a shape no storage can hold, before an allocation turns it into an arithmetic error. */
internal fun requireNonNegativeShape(rows: Int, cols: Int) {
    requireShape(rows >= 0 && cols >= 0) { "negative shape: ${rows}x$cols" }
}
