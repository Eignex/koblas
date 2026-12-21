package com.eignex.koblas.internal.jvm25.host

import com.eignex.koblas.internal.host.baseIndex
import com.eignex.koblas.internal.storage.selectedRowEnd
import com.eignex.koblas.internal.storage.selectedRowStart
import java.lang.foreign.Arena
import java.lang.foreign.MemorySegment
import java.lang.foreign.ValueLayout.JAVA_DOUBLE
import kotlin.math.abs

// Non-critical downcalls require native segments, so each call stages its operands in a confined arena.
internal class NativeVector(
    val segment: MemorySegment,
    val increment: Int,
    private val values: DoubleArray,
    private val size: Int,
    private val stride: Int,
    private val base: Int,
) {
    // Writing gaps could restore stale values over an interleaved operand's result.
    fun writeBack() {
        if (size == 0) return
        val step = if (size == 1) 1 else abs(stride)
        if (step == 1) {
            MemorySegment.copy(segment, JAVA_DOUBLE, 0L, values, base, size)
            return
        }
        var target = base
        var source = 0L
        repeat(size) {
            values[target] = segment.getAtIndex(JAVA_DOUBLE, source)
            target += step
            source++
        }
    }
}

internal fun packedIncrement(size: Int, stride: Int): Int = if (size <= 1 || stride > 0) 1 else -1

// Pack in ascending address order. The sign of the increment preserves logical order.
internal fun Arena.stageVectorSegment(
    values: DoubleArray,
    offset: Int,
    size: Int,
    stride: Int,
    read: Boolean = true,
): MemorySegment {
    val base = baseIndex(offset, stride, size)
    val segment = allocate(JAVA_DOUBLE, maxOf(1, size).toLong())
    if (read && size > 0) {
        val step = if (size == 1) 1 else abs(stride)
        if (step == 1) {
            MemorySegment.copy(values, base, segment, JAVA_DOUBLE, 0L, size)
        } else {
            var source = base
            repeat(size) { target ->
                segment.setAtIndex(JAVA_DOUBLE, target.toLong(), values[source])
                source += step
            }
        }
    }
    return segment
}

internal fun Arena.stageVector(
    values: DoubleArray,
    offset: Int,
    size: Int,
    stride: Int,
    read: Boolean = true,
): NativeVector = NativeVector(
    stageVectorSegment(values, offset, size, stride, read),
    packedIncrement(size, stride),
    values,
    size,
    stride,
    baseIndex(offset, stride, size),
)

internal class NativeMatrix(
    val segment: MemorySegment,
    val leadingDimension: Int,
    private val values: DoubleArray,
    private val offset: Int,
    private val rows: Int,
    private val columns: Int,
    private val sourceLeadingDimension: Int,
    private val lower: Boolean?,
    private val unitDiag: Boolean,
) {
    fun writeBack() {
        if (rows == 0 || columns == 0) return
        if (lower == null && sourceLeadingDimension == rows) {
            MemorySegment.copy(segment, JAVA_DOUBLE, 0L, values, offset, rows * columns)
            return
        }
        val rowSpan = rows.toLong()
        for (column in 0 until columns) {
            val start = storedRowStart(column, rows, lower, unitDiag)
            val end = storedRowEnd(column, rows, lower, unitDiag)
            val count = end - start
            if (count > 0) {
                MemorySegment.copy(
                    segment,
                    JAVA_DOUBLE,
                    (start.toLong() + column * rowSpan) * DOUBLE_BYTES,
                    values,
                    offset + start + column * sourceLeadingDimension,
                    count,
                )
            }
        }
    }
}

@Suppress("LongParameterList")
internal fun Arena.stageMatrixSegment(
    values: DoubleArray,
    offset: Int,
    rows: Int,
    columns: Int,
    leadingDimension: Int,
    lower: Boolean? = null,
    unitDiag: Boolean = false,
    read: Boolean = true,
): MemorySegment {
    val span = rows.toLong() * columns
    val segment = allocate(JAVA_DOUBLE, maxOf(1L, span))
    if (read && rows > 0 && columns > 0) {
        if (lower == null && leadingDimension == rows) {
            MemorySegment.copy(values, offset, segment, JAVA_DOUBLE, 0L, rows * columns)
        } else {
            val rowSpan = rows.toLong()
            for (column in 0 until columns) {
                val start = storedRowStart(column, rows, lower, unitDiag)
                val end = storedRowEnd(column, rows, lower, unitDiag)
                val count = end - start
                if (count > 0) {
                    MemorySegment.copy(
                        values,
                        offset + start + column * leadingDimension,
                        segment,
                        JAVA_DOUBLE,
                        (start.toLong() + column * rowSpan) * DOUBLE_BYTES,
                        count,
                    )
                }
            }
        }
    }
    return segment
}

/** The triangle and unit diagonal restrictions apply to both transfer and writeback. */
@Suppress("LongParameterList")
internal fun Arena.stageMatrix(
    values: DoubleArray,
    offset: Int,
    rows: Int,
    columns: Int,
    leadingDimension: Int,
    lower: Boolean? = null,
    unitDiag: Boolean = false,
    read: Boolean = true,
): NativeMatrix = NativeMatrix(
    stageMatrixSegment(values, offset, rows, columns, leadingDimension, lower, unitDiag, read),
    maxOf(1, rows),
    values,
    offset,
    rows,
    columns,
    leadingDimension,
    lower,
    unitDiag,
)

private const val DOUBLE_BYTES = 8L

private fun storedRowStart(column: Int, rows: Int, lower: Boolean?, unitDiag: Boolean): Int {
    val first = selectedRowStart(column, rows, lower)
    return if (unitDiag && lower == true && first < rows) first + 1 else first
}

private fun storedRowEnd(column: Int, rows: Int, lower: Boolean?, unitDiag: Boolean): Int {
    val end = selectedRowEnd(column, rows, lower)
    return if (unitDiag && lower == false) minOf(column, rows) else end
}
