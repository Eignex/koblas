package com.eignex.koblas.internal.jvm25.host

import com.eignex.koblas.internal.host.baseIndex
import com.eignex.koblas.internal.storage.selectedRowEnd
import com.eignex.koblas.internal.storage.selectedRowStart
import java.lang.foreign.Arena
import java.lang.foreign.MemorySegment
import java.lang.foreign.ValueLayout.JAVA_DOUBLE
import kotlin.math.abs

/**
 * Operands copied into native memory for one call.
 *
 * Non-critical downcalls cannot accept heap segments, so measured vendor calls include this copy.
 * A confined arena closes even on exceptions; concurrent calls share no segments.
 */
internal class NativeVector(
    /** The native copy handed to BLAS. */
    val segment: MemorySegment,
    /** The packed BLAS increment, which keeps the vector's sign except for a singleton. */
    val increment: Int,
    private val values: DoubleArray,
    private val size: Int,
    private val stride: Int,
    private val base: Int,
) {
    /**
     * Write back only the vector's entries. Copying gaps in a strided span could overwrite another
     * interleaved operand's result with its pre-call snapshot. Unit strides allow a bulk copy.
     */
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

/** Packed BLAS increment matching [stageVectorSegment]'s ascending physical layout. */
internal fun packedIncrement(size: Int, stride: Int): Int = if (size <= 1 || stride > 0) 1 else -1

/**
 * Packs only the addressed entries of the vector window into native memory in ascending physical order,
 * returning the segment directly for read-only operands without allocating a write-back wrapper.
 */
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

/** Packs a mutable vector window with a write-back handle. */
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

/** A logical matrix region copied to one call's native arena. */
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
    /** Writes only selected logical entries, preserving padding and the other triangle, using bulk segment copies. */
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

/** Packs a read-only matrix region using bulk segment copies without allocating a write-back wrapper. */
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

/** Packs a mutable matrix region; [lower] and [unitDiag] control both transfer and writeback. */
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
