@file:Suppress("LongParameterList") // Validated BLAS operands and portable matrix schedules.

package com.eignex.koblas.internal.scheduling

import com.eignex.koblas.internal.kernels.KernelSet
import com.eignex.koblas.internal.kernels.PanelWork
import com.eignex.koblas.internal.kernels.scalar.ScalarVectorKernels
import com.eignex.koblas.internal.storage.selectedRowEnd
import com.eignex.koblas.internal.storage.selectedRowStart

// Each routine here runs after its entry point has settled an empty operand and a zero alpha.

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
            var at = off
            for (i in 0 until len) {
                v[at] = 0.0
                at += stride
            }
        }

        beta != 1.0 -> ScalarVectorKernels.scale(v, off, beta, len, stride)
    }
}

/** Visits [columns] in groups of at most [group], clamped to at least one. */
internal inline fun forEachPanel(columns: Int, group: Int, action: (start: Int, width: Int) -> Unit) {
    val step = maxOf(1, group)
    var start = 0
    while (start < columns) {
        val width = minOf(columns - start, step)
        action(start, width)
        start += width
    }
}

/** Row strip kept resident in L1 cache across column panels of large Level 2 routines. */
private const val LEVEL2_ROW_BLOCK = 2048

/** Minimum columns before gathering a strided vector into a contiguous strip pays for the copy. */
private const val LEVEL2_GATHER_MIN_COLUMNS = 8

/** Matrix snapshots can reach the same panel schedule without a transient matrix container. */
internal fun KernelSet.scheduleGemv(
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    rows: Int,
    columns: Int,
    x: DoubleArray,
    xOffset: Int,
    xStride: Int,
    beta: Double,
    y: DoubleArray,
    yOffset: Int,
    yStride: Int,
    transpose: Boolean,
) {
    val panels = this.panels
    if (transpose) {
        val stripRows = minOf(rows, LEVEL2_ROW_BLOCK)
        val gatherX = xStride != 1 && columns >= LEVEL2_GATHER_MIN_COLUMNS && panels.gathersMultiDot(stripRows)
        if (gatherX) {
            val scratch = DoubleArray(stripRows)
            val group = panels.executionGroup(PanelWork.MultiDot, stripRows, columns, true)
            forEachPanel(rows, LEVEL2_ROW_BLOCK) { rowStart, rowCount ->
                gatherVector(x, xOffset + rowStart * xStride, xStride, rowCount, scratch)
                val stripBeta = if (rowStart == 0) beta else 1.0
                forEachPanel(columns, group) { start, width ->
                    panels.multiDot(
                        alpha, a, aOffset + rowStart + start * lda, lda, scratch,
                        0, 1, rowCount, width, stripBeta, y,
                        yOffset + start * yStride, yStride,
                    )
                }
            }
            return
        }
        val group = panels.executionGroup(PanelWork.MultiDot, stripRows, columns, xStride == 1)
        if (rows > LEVEL2_ROW_BLOCK && columns > 1) {
            forEachPanel(rows, LEVEL2_ROW_BLOCK) { rowStart, rowCount ->
                val stripBeta = if (rowStart == 0) beta else 1.0
                forEachPanel(columns, group) { start, width ->
                    panels.multiDot(
                        alpha, a, aOffset + rowStart + start * lda, lda, x,
                        xOffset + rowStart * xStride, xStride, rowCount, width, stripBeta, y,
                        yOffset + start * yStride, yStride,
                    )
                }
            }
        } else {
            forEachPanel(columns, group) { start, width ->
                panels.multiDot(
                    alpha, a, aOffset + start * lda, lda, x,
                    xOffset, xStride, rows, width, beta, y,
                    yOffset + start * yStride, yStride,
                )
            }
        }
    } else {
        val stripRows = minOf(rows, LEVEL2_ROW_BLOCK)
        val stageY = yStride != 1 && columns >= LEVEL2_GATHER_MIN_COLUMNS && panels.gathersMultiDot(stripRows)
        if (stageY) {
            val scratch = DoubleArray(stripRows)
            val group = panels.executionGroup(PanelWork.ColumnUpdate, stripRows, columns, true)
            forEachPanel(rows, LEVEL2_ROW_BLOCK) { rowStart, rowCount ->
                val yStripOff = yOffset + rowStart * yStride
                stageScaledVector(y, yStripOff, yStride, rowCount, beta, scratch)
                forEachPanel(columns, group) { start, width ->
                    panels.columnUpdate(
                        alpha, a, aOffset + rowStart + start * lda, lda, x,
                        xOffset + start * xStride, xStride, rowCount, width, scratch, 0, 1,
                    )
                }
                scatterVector(scratch, y, yStripOff, yStride, rowCount)
            }
            return
        }
        val group = panels.executionGroup(PanelWork.ColumnUpdate, stripRows, columns, yStride == 1)
        if (rows > LEVEL2_ROW_BLOCK && columns > group) {
            forEachPanel(rows, LEVEL2_ROW_BLOCK) { rowStart, rowCount ->
                val yStripOff = yOffset + rowStart * yStride
                applyBeta(y, yStripOff, rowCount, beta, yStride)
                forEachPanel(columns, group) { start, width ->
                    panels.columnUpdate(
                        alpha, a, aOffset + rowStart + start * lda, lda, x,
                        xOffset + start * xStride, xStride, rowCount, width, y, yStripOff, yStride,
                    )
                }
            }
        } else {
            applyBeta(y, yOffset, rows, beta, yStride)
            forEachPanel(columns, group) { start, width ->
                panels.columnUpdate(
                    alpha, a, aOffset + start * lda, lda, x,
                    xOffset + start * xStride, xStride, rows, width, y, yOffset, yStride,
                )
            }
        }
    }
}

internal fun gatherVector(source: DoubleArray, offset: Int, stride: Int, count: Int, destination: DoubleArray) {
    var from = offset
    for (i in 0 until count) {
        destination[i] = source[from]
        from += stride
    }
}

private fun stageScaledVector(
    source: DoubleArray,
    offset: Int,
    stride: Int,
    count: Int,
    beta: Double,
    destination: DoubleArray,
) {
    when (beta) {
        0.0 -> destination.fill(0.0, 0, count)

        1.0 -> gatherVector(source, offset, stride, count, destination)

        else -> {
            var from = offset
            for (i in 0 until count) {
                destination[i] = beta * source[from]
                from += stride
            }
        }
    }
}

private fun scatterVector(source: DoubleArray, destination: DoubleArray, offset: Int, stride: Int, count: Int) {
    var to = offset
    for (i in 0 until count) {
        destination[to] = source[i]
        to += stride
    }
}

internal fun KernelSet.scheduleSymv(
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    order: Int,
    x: DoubleArray,
    xOffset: Int,
    xStride: Int,
    beta: Double,
    y: DoubleArray,
    yOffset: Int,
    yStride: Int,
    lower: Boolean,
) {
    val panels = this.panels
    val n = order
    applyBeta(y, yOffset, n, beta, yStride)
    val group = panels.executionGroup(PanelWork.CoupledDotUpdate, n, n, xStride == 1 && yStride == 1)
    forEachTrianglePanel(n, group, lower, fromDiagonal = false) { start, width, window, rows ->
        symmetricCorner(alpha, a, aOffset, lda, x, xOffset, xStride, y, yOffset, yStride, start, width, lower)
        if (rows > 0) {
            if (rows > LEVEL2_ROW_BLOCK) {
                forEachPanel(rows, LEVEL2_ROW_BLOCK) { rowOffset, rowCount ->
                    val strip = window + rowOffset
                    panels.coupledUpdateDot(
                        alpha, a, aOffset + strip + start * lda, lda, x,
                        xOffset + strip * xStride, rowCount, width, y, yOffset + strip * yStride, x,
                        xOffset + start * xStride, y, yOffset + start * yStride, xStride, yStride,
                        xStride, yStride,
                    )
                }
            } else {
                panels.coupledUpdateDot(
                    alpha, a, aOffset + window + start * lda, lda, x,
                    xOffset + window * xStride, rows, width, y, yOffset + window * yStride, x,
                    xOffset + start * xStride, y, yOffset + start * yStride, xStride, yStride,
                    xStride, yStride,
                )
            }
        }
    }
}

/**
 * The square block where a group's own columns and rows meet, which the shared window cannot reach.
 *
 * Every stored position in it contributes twice, once down its column and once along the mirrored row,
 * except the diagonal which is its own mirror.
 */
private fun symmetricCorner(
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    x: DoubleArray,
    xOffset: Int,
    xStride: Int,
    y: DoubleArray,
    yOffset: Int,
    yStride: Int,
    start: Int,
    width: Int,
    lower: Boolean,
) {
    for (c in start until start + width) {
        val coefficient = alpha * x[xOffset + c * xStride]
        val col = aOffset + c * lda
        val diagonal = a[col + c]
        var mirrored = 0.0
        val first = if (lower) c + 1 else start
        val last = if (lower) start + width else c
        var yi = yOffset + first * yStride
        var xi = xOffset + first * xStride
        for (i in first until last) {
            val value = a[col + i]
            y[yi] += coefficient * value
            mirrored += value * x[xi]
            yi += yStride
            xi += xStride
        }
        y[yOffset + c * yStride] += coefficient * diagonal + alpha * mirrored
    }
}

internal fun KernelSet.scheduleGer(
    alpha: Double,
    sx: DoubleArray,
    sxOffset: Int,
    sxStride: Int,
    sy: DoubleArray,
    syOffset: Int,
    syStride: Int,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    rows: Int,
    columns: Int,
) {
    val panels = this.panels
    val stripRows = minOf(rows, LEVEL2_ROW_BLOCK)
    val gatherX = sxStride != 1 && columns >= LEVEL2_GATHER_MIN_COLUMNS && panels.gathersMultiDot(stripRows)
    if (gatherX) {
        val scratch = DoubleArray(stripRows)
        forEachPanel(rows, LEVEL2_ROW_BLOCK) { rowStart, rowCount ->
            gatherVector(sx, sxOffset + rowStart * sxStride, sxStride, rowCount, scratch)
            panels.rankUpdate(
                alpha, a, aOffset + rowStart, lda,
                scratch, 0, 1, rowCount, columns,
                sy, syOffset, syStride,
            )
        }
        return
    }
    if (rows > LEVEL2_ROW_BLOCK && columns > 1) {
        forEachPanel(rows, LEVEL2_ROW_BLOCK) { rowStart, rowCount ->
            panels.rankUpdate(
                alpha, a, aOffset + rowStart, lda,
                sx, sxOffset + rowStart * sxStride, sxStride, rowCount, columns,
                sy, syOffset, syStride,
            )
        }
    } else {
        panels.rankUpdate(
            alpha, a, aOffset, lda,
            sx, sxOffset, sxStride, rows, columns,
            sy, syOffset, syStride,
        )
    }
}

/** The shared rank-update panel includes one diagonal entry. Only the remaining corner needs scalar updates. */
private inline fun forEachRankCornerColumn(
    start: Int,
    width: Int,
    lower: Boolean,
    action: (column: Int, first: Int, end: Int) -> Unit,
) {
    for (column in start until start + width) {
        val first = if (lower) column else start + 1
        val end = if (lower) start + width - 1 else column + 1
        action(column, first, end)
    }
}

internal fun KernelSet.scheduleSyr2(
    alpha: Double,
    xv: DoubleArray,
    xOrigin: Int,
    xStep: Int,
    yv: DoubleArray,
    yOrigin: Int,
    yStep: Int,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    order: Int,
    lower: Boolean,
) {
    val panels = this.panels
    val n = order
    val group = panels.executionGroup(PanelWork.RankUpdate, n, n, xStep == 1 && yStep == 1)
    forEachTrianglePanel(n, group, lower, fromDiagonal = true) { start, width, window, rows ->
        forEachRankCornerColumn(start, width, lower) { c, first, end ->
            val axc = alpha * xv[xOrigin + c * xStep]
            val ayc = alpha * yv[yOrigin + c * yStep]
            val col = aOffset + c * lda
            var xi = xOrigin + first * xStep
            var yi = yOrigin + first * yStep
            for (i in first until end) {
                a[col + i] += xv[xi] * ayc + yv[yi] * axc
                xi += xStep
                yi += yStep
            }
        }
        panels.rankTwoUpdate(
            alpha, a, aOffset + window + start * lda, lda,
            xv, xOrigin + window * xStep, xStep, yv, yOrigin + window * yStep, yStep, rows, width,
            yv, yOrigin + start * yStep, yStep, xv, xOrigin + start * xStep, xStep,
        )
    }
}

/** Solve `op(T) · x = b` or multiply `x = op(T) · x` in place. */
internal fun KernelSet.scheduleTriangularVector(
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    order: Int,
    x: DoubleArray,
    xOffset: Int,
    xStride: Int,
    lower: Boolean,
    transpose: Boolean,
    unitDiag: Boolean,
    solve: Boolean,
) {
    val panels = this.panels
    val effectiveLower = lower != transpose
    val n = order
    val coefficient = if (solve) -1.0 else 1.0

    fun panel(start: Int, size: Int) {
        val outside = if (lower) start + size else 0
        val outsideRows = if (lower) n - outside else start
        if (outsideRows == 0) return
        val block = aOffset + outside + start * lda
        if (transpose) {
            panels.multiDot(
                coefficient, a, block, lda, x, xOffset + outside * xStride, xStride, outsideRows, size,
                1.0, x, xOffset + start * xStride, xStride,
            )
        } else {
            panels.columnUpdate(
                coefficient, a, block, lda, x, xOffset + start * xStride, xStride, outsideRows, size,
                x, xOffset + outside * xStride, xStride,
            )
        }
    }
    forEachTriangularBlock(n, TRIANGULAR_VECTOR_BLOCK, effectiveLower, solve) { start, size, _, _ ->
        if (transpose == solve) panel(start, size)
        val origin = xOffset + start * xStride
        triangular.diagonal(
            solve, a, lda, start, size, transpose, effectiveLower, unitDiag,
            x, origin, xStride, 1, 1, aOffset,
        )
        if (transpose != solve) panel(start, size)
    }
}

internal fun KernelSet.scheduleSyr(
    alpha: Double,
    xv: DoubleArray,
    origin: Int,
    step: Int,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    order: Int,
    lower: Boolean,
) {
    val n = order
    val panels = this.panels
    val group = panels.executionGroup(PanelWork.RankUpdate, n, n, step == 1)
    forEachTrianglePanel(n, group, lower, fromDiagonal = true) { start, width, window, rows ->
        forEachRankCornerColumn(start, width, lower) { c, first, end ->
            val coefficient = alpha * xv[origin + c * step]
            val col = aOffset + c * lda
            var xi = origin + first * step
            for (i in first until end) {
                a[col + i] += coefficient * xv[xi]
                xi += step
            }
        }
        panels.rankUpdate(
            alpha, a, aOffset + window + start * lda, lda, xv,
            origin + window * step, step, rows, width,
            xv, origin + start * step, step,
        )
    }
}
