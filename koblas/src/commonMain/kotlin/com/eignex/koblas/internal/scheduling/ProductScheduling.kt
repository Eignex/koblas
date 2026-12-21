@file:Suppress("LongParameterList") // a product carries both operands, both transpose flags and three extents

package com.eignex.koblas.internal.scheduling

import com.eignex.koblas.internal.kernels.*
import com.eignex.koblas.internal.storage.BufferPool
import com.eignex.koblas.internal.storage.borrow
import com.eignex.koblas.internal.storage.selectedRowEnd
import com.eignex.koblas.internal.storage.selectedRowStart

/*
 * Shared scheduling for `C = alpha * op(A) * op(B) + beta * C`.
 * Large windows pack cache blocks for [PackedProductKernels.productBlock]; small or thin ones use Level 2 panels.
 * Beta applies once per destination window, on the first depth block or unpacked column writeback.
 * Offsets and leading dimensions let structured routines pass strips and blocks without copying.
 * `lower == null` writes the full destination; `true` writes the lower triangle; `false` writes the upper triangle.
 */

/** Destination rows one cache block covers. */
internal const val PRODUCT_BLOCK_ROWS: Int = 128

/** Destination columns one cache block covers. */
internal const val PRODUCT_BLOCK_COLUMNS: Int = 256

/**
 * Depth accumulated before touching the destination again. Deeper blocks trade fewer destination passes
 * for larger packed panels. Cache geometry is independent of the backend's register tile.
 */
internal const val PRODUCT_BLOCK_DEPTH: Int = 128

/**
 * Executes the path selected by this window's extents, including strips passed by structured routines.
 * Packing must amortize both operand copies; other windows use panels over the original storage.
 */
internal fun productWindow(
    kernels: KernelSet,
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    transposeA: Boolean,
    b: DoubleArray,
    bOffset: Int,
    ldb: Int,
    transposeB: Boolean,
    beta: Double,
    c: DoubleArray,
    cOffset: Int,
    ldc: Int,
    m: Int,
    n: Int,
    k: Int,
    lower: Boolean?,
    arrays: BufferPool?,
) {
    if (m <= 0 || n <= 0) return
    if (k <= 0) {
        scaleRegion(c, cOffset, m, n, ldc, beta, lower)
        return
    }
    val products = kernels.products
    if (products.packsProduct(m, n, k)) {
        blockedProduct(
            products, alpha, a, aOffset, lda, transposeA,
            b, bOffset, ldb, transposeB,
            beta, c, cOffset, ldc, m, n, k, lower, arrays,
        )
    } else {
        directProduct(
            kernels.panels, alpha, a, aOffset, lda, transposeA,
            b, bOffset, ldb, transposeB,
            beta, c, cOffset, ldc, m, n, k, lower, arrays,
        )
    }
}

/** Transient cache-block packing, with a tile-sized merge buffer for a selected triangle. */
private fun blockedProduct(
    kernels: PackedProductKernels,
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    transposeA: Boolean,
    b: DoubleArray,
    bOffset: Int,
    ldb: Int,
    transposeB: Boolean,
    beta: Double,
    c: DoubleArray,
    cOffset: Int,
    ldc: Int,
    m: Int,
    n: Int,
    k: Int,
    lower: Boolean?,
    arrays: BufferPool?,
) {
    val blockRows = productBlockRows(kernels, m)
    val blockColumns = productBlockColumns(kernels, n)
    val blockDepth = productBlockDepth(k)
    val leftSize = arrays.scratchCapacity(blockRows * blockDepth)
    val rightSize = arrays.scratchCapacity(blockColumns * blockDepth)
    val edgeSize = if (lower == null) 0 else kernels.tileRows * kernels.tileColumns
    arrays.borrow(leftSize) { left ->
        arrays.borrow(rightSize) { right ->
            arrays.borrow(edgeSize) { edge ->
                blockedProductCore(
                    kernels, alpha, a, aOffset, lda, transposeA, left,
                    b, bOffset, ldb, transposeB, right,
                    beta, c, cOffset, ldc, m, n, k, blockRows, blockColumns, blockDepth, lower, edge,
                )
            }
        }
    }
}

/** The destination rows one block covers, rounded to whole tiles. */
internal fun productBlockRows(kernels: PackedProductKernels, m: Int): Int =
    blockExtent(PRODUCT_BLOCK_ROWS, kernels.tileRows, m)

/** The destination columns one block covers, rounded to whole tiles. */
internal fun productBlockColumns(kernels: PackedProductKernels, n: Int): Int =
    blockExtent(PRODUCT_BLOCK_COLUMNS, kernels.tileColumns, n)

/** The shared-dimension steps one block accumulates, which needs no rounding. */
internal fun productBlockDepth(k: Int): Int = minOf(PRODUCT_BLOCK_DEPTH, k)

/** Whether the destination window lies wholly outside the selected triangle. */
internal fun outsideTriangle(
    row: Int,
    rowCount: Int,
    column: Int,
    columnCount: Int,
    lower: Boolean?,
): Boolean = when (lower) {
    null -> false
    true -> row + rowCount - 1 < column
    false -> row > column + columnCount - 1
}

/** Whether every entry of a destination window is selected, so the window is written as an ordinary one. */
internal fun insideTriangle(
    row: Int,
    rowCount: Int,
    column: Int,
    columnCount: Int,
    lower: Boolean?,
): Boolean = when (lower) {
    null -> true
    true -> row >= column + columnCount - 1
    false -> row + rowCount - 1 <= column
}

/** Pack the right panel once per column and depth block, then reuse it across selected row blocks. */
private fun blockedProductCore(
    kernels: PackedProductKernels,
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    transposeA: Boolean,
    left: DoubleArray,
    b: DoubleArray,
    bOffset: Int,
    ldb: Int,
    transposeB: Boolean,
    right: DoubleArray,
    beta: Double,
    c: DoubleArray,
    cOffset: Int,
    ldc: Int,
    m: Int,
    n: Int,
    k: Int,
    blockRows: Int,
    blockColumns: Int,
    blockDepth: Int,
    lower: Boolean?,
    edge: DoubleArray,
) {
    val tileRows = kernels.tileRows
    val tileColumns = kernels.tileColumns
    forEachPanel(n, blockColumns) columns@{ column, columnCount ->
        if (outsideTriangle(0, m, column, columnCount, lower)) return@columns
        forEachPanel(k, blockDepth) { step, depth ->
            kernels.packPanel(b, bOffset, ldb, !transposeB, column, step, columnCount, depth, right, 0, tileColumns)
            val leftStride = depth * tileRows
            val rightStride = depth * tileColumns
            val blockBeta = if (step == 0) beta else 1.0
            forEachPanel(m, blockRows) rows@{ row, rowCount ->
                if (outsideTriangle(row, rowCount, column, columnCount, lower)) return@rows
                kernels.packPanel(a, aOffset, lda, transposeA, row, step, rowCount, depth, left, 0, tileRows)
                if (insideTriangle(row, rowCount, column, columnCount, lower)) {
                    kernels.productBlock(
                        alpha, left, 0, leftStride, right, 0, rightStride,
                        rowCount, columnCount, depth, blockBeta, c, cOffset + row + column * ldc, ldc,
                    )
                } else {
                    selectedBlock(
                        kernels, alpha, left, leftStride, right, rightStride,
                        row, rowCount, column, columnCount, depth, blockBeta, c, cOffset, ldc, lower!!, edge,
                    )
                }
            }
        }
    }
}

/** Fused blocked SYR2K accumulating `A·Bᵀ + B·Aᵀ` per destination block while C stays cache-resident. */
internal fun fusedSyr2kWindow(
    kernels: KernelSet,
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    b: DoubleArray,
    bOffset: Int,
    ldb: Int,
    transpose: Boolean,
    beta: Double,
    c: DoubleArray,
    cOffset: Int,
    ldc: Int,
    m: Int,
    n: Int,
    k: Int,
    lower: Boolean,
    arrays: BufferPool?,
) {
    if (m <= 0 || n <= 0) return
    if (k <= 0) {
        scaleRegion(c, cOffset, m, n, ldc, beta, lower)
        return
    }
    val products = kernels.products
    if (!products.packsProduct(m, n, k)) {
        directProduct(
            kernels.panels, alpha, a, aOffset, lda, transpose, b, bOffset, ldb, !transpose,
            beta, c, cOffset, ldc, m, n, k, lower, arrays,
        )
        directProduct(
            kernels.panels, alpha, b, bOffset, ldb, transpose, a, aOffset, lda, !transpose,
            1.0, c, cOffset, ldc, m, n, k, lower, arrays,
        )
        return
    }
    val blockRows = productBlockRows(products, m)
    val blockColumns = productBlockColumns(products, n)
    val blockDepth = productBlockDepth(k)
    val leftSize = arrays.scratchCapacity(blockRows * blockDepth)
    val rightSize = arrays.scratchCapacity(blockColumns * blockDepth)
    val edgeSize = products.tileRows * products.tileColumns
    val tileRows = products.tileRows
    val tileColumns = products.tileColumns
    arrays.borrow(leftSize) { left ->
        arrays.borrow(rightSize) { rightB ->
            arrays.borrow(rightSize) { rightA ->
                arrays.borrow(edgeSize) { edge ->
                    forEachPanel(n, blockColumns) columns@{ column, columnCount ->
                        if (outsideTriangle(0, m, column, columnCount, lower)) return@columns
                        forEachPanel(k, blockDepth) { step, depth ->
                            products.packPanel(
                                b, bOffset, ldb, transpose, column, step, columnCount, depth, rightB, 0, tileColumns,
                            )
                            products.packPanel(
                                a, aOffset, lda, transpose, column, step, columnCount, depth, rightA, 0, tileColumns,
                            )
                            val leftStride = depth * tileRows
                            val rightStride = depth * tileColumns
                            val blockBeta = if (step == 0) beta else 1.0
                            forEachPanel(m, blockRows) rows@{ row, rowCount ->
                                if (outsideTriangle(row, rowCount, column, columnCount, lower)) return@rows
                                products.packPanel(
                                    a, aOffset, lda, transpose, row, step, rowCount, depth, left, 0, tileRows,
                                )
                                if (insideTriangle(row, rowCount, column, columnCount, lower)) {
                                    products.productBlock(
                                        alpha, left, 0, leftStride, rightB, 0, rightStride,
                                        rowCount, columnCount, depth, blockBeta, c, cOffset + row + column * ldc, ldc,
                                    )
                                } else {
                                    selectedBlock(
                                        products, alpha, left, leftStride, rightB, rightStride,
                                        row, rowCount, column, columnCount, depth, blockBeta,
                                        c, cOffset, ldc, lower, edge,
                                    )
                                }
                                products.packPanel(
                                    b, bOffset, ldb, transpose, row, step, rowCount, depth, left, 0, tileRows,
                                )
                                if (insideTriangle(row, rowCount, column, columnCount, lower)) {
                                    products.productBlock(
                                        alpha, left, 0, leftStride, rightA, 0, rightStride,
                                        rowCount, columnCount, depth, 1.0, c, cOffset + row + column * ldc, ldc,
                                    )
                                } else {
                                    selectedBlock(
                                        products, alpha, left, leftStride, rightA, rightStride,
                                        row, rowCount, column, columnCount, depth, 1.0,
                                        c, cOffset, ldc, lower, edge,
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/** Only tiles crossing the diagonal need a temporary buffer; contiguous inside-triangle strips are batched. */
private fun selectedBlock(
    kernels: PackedProductKernels,
    alpha: Double,
    leftPanel: DoubleArray,
    leftStride: Int,
    rightPanel: DoubleArray,
    rightStride: Int,
    row: Int,
    rowCount: Int,
    column: Int,
    columnCount: Int,
    depth: Int,
    beta: Double,
    c: DoubleArray,
    cOffset: Int,
    ldc: Int,
    lower: Boolean,
    edge: DoubleArray,
) {
    val tileRows = kernels.tileRows
    var rightTile = 0
    forEachPanel(columnCount, kernels.tileColumns) { tileColumn, columns ->
        val from = column + tileColumn
        var leftTile = 0
        var stripStartRow = -1
        var stripStartTile = 0
        var stripRows = 0
        forEachPanel(rowCount, tileRows) { tileRow, rows ->
            val at = row + tileRow
            if (!outsideTriangle(at, rows, from, columns, lower)) {
                if (insideTriangle(at, rows, from, columns, lower)) {
                    if (stripStartRow < 0) {
                        stripStartRow = at
                        stripStartTile = leftTile
                        stripRows = rows
                    } else {
                        stripRows += rows
                    }
                } else {
                    if (stripStartRow >= 0) {
                        kernels.productBlock(
                            alpha, leftPanel, stripStartTile, leftStride, rightPanel, rightTile, rightStride,
                            stripRows, columns, depth, beta, c, cOffset + stripStartRow + from * ldc, ldc,
                        )
                        stripStartRow = -1
                    }
                    val target = cOffset + at + from * ldc
                    kernels.productBlock(
                        alpha, leftPanel, leftTile, leftStride, rightPanel, rightTile, rightStride,
                        rows, columns, depth, 0.0, edge, 0, tileRows,
                    )
                    mergeSelected(edge, tileRows, rows, columns, beta, c, target, ldc, at, from, lower)
                }
            }
            leftTile += leftStride
        }
        if (stripStartRow >= 0) {
            kernels.productBlock(
                alpha, leftPanel, stripStartTile, leftStride, rightPanel, rightTile, rightStride,
                stripRows, columns, depth, beta, c, cOffset + stripStartRow + from * ldc, ldc,
            )
        }
        rightTile += rightStride
    }
}

private fun mergeSelected(
    edge: DoubleArray,
    tileRows: Int,
    rows: Int,
    columns: Int,
    beta: Double,
    c: DoubleArray,
    at: Int,
    ldc: Int,
    rowOrigin: Int,
    columnOrigin: Int,
    lower: Boolean,
) {
    for (column in 0 until columns) {
        val globalColumn = columnOrigin + column
        val first = if (lower) maxOf(0, globalColumn - rowOrigin) else 0
        val end = if (lower) rows else minOf(rows, globalColumn - rowOrigin + 1)
        if (first >= end) continue
        val target = at + column * ldc
        val source = column * tileRows
        when (beta) {
            0.0 -> for (row in first until end) c[target + row] = edge[source + row]
            1.0 -> for (row in first until end) c[target + row] += edge[source + row]
            else -> for (row in first until end) c[target + row] = edge[source + row] + beta * c[target + row]
        }
    }
}

private fun directProduct(
    panels: PanelKernels,
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    transposeA: Boolean,
    b: DoubleArray,
    bOffset: Int,
    ldb: Int,
    transposeB: Boolean,
    beta: Double,
    c: DoubleArray,
    cOffset: Int,
    ldc: Int,
    m: Int,
    n: Int,
    k: Int,
    lower: Boolean?,
    arrays: BufferPool?,
) {
    val columnStride = if (transposeB) 1 else ldb
    val coefficientStride = if (transposeB) ldb else 1
    if (transposeA) {
        reducedProduct(
            panels, alpha, a, aOffset, lda, b, bOffset, columnStride, coefficientStride,
            beta, c, cOffset, ldc, m, n, k, lower, arrays,
        )
        return
    }
    val chunk = minOf(m, PRODUCT_BLOCK_ROWS)
    val group = panels.executionGroup(PanelWork.ColumnUpdate, chunk, k)
    forEachProductColumn(m, n, lower) { column, first, rows ->
        val coefficients = bOffset + column * columnStride
        forEachPanel(rows, chunk) { offset, height ->
            val row = first + offset
            val target = cOffset + row + column * ldc
            applyBeta(c, target, height, beta)
            forEachPanel(k, group) { step, width ->
                panels.columnUpdate(
                    alpha, a, aOffset + row + step * lda, lda,
                    b, coefficients + step * coefficientStride, coefficientStride,
                    height, width, c, target, 1,
                )
            }
        }
    }
}

private fun reducedProduct(
    panels: PanelKernels,
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    b: DoubleArray,
    bOffset: Int,
    columnStride: Int,
    coefficientStride: Int,
    beta: Double,
    c: DoubleArray,
    cOffset: Int,
    ldc: Int,
    m: Int,
    n: Int,
    k: Int,
    lower: Boolean?,
    arrays: BufferPool?,
) {
    val group = panels.executionGroup(PanelWork.MultiDot, k, m)
    val gathers = coefficientStride != 1 && m >= DIRECT_GATHER_MINIMUM_ROWS && panels.gathersMultiDot(k)
    arrays.borrow(if (gathers) arrays.scratchCapacity(k) else 0) { gathered ->
        val values = if (gathers) gathered else b
        val stride = if (gathers) 1 else coefficientStride
        forEachProductColumn(m, n, lower) { column, first, rows ->
            val coefficients = bOffset + column * columnStride
            if (gathers) {
                var from = coefficients
                for (p in 0 until k) {
                    gathered[p] = b[from]
                    from += coefficientStride
                }
            }
            forEachPanel(rows, group) { offset, width ->
                val row = first + offset
                panels.multiDot(
                    alpha, a, aOffset + row * lda, lda,
                    values, if (gathers) 0 else coefficients, stride,
                    k, width, beta, c, cOffset + row + column * ldc, 1,
                )
            }
        }
    }
}

/** An unselected column needs neither a coefficient gather nor a destination update. */
private inline fun forEachProductColumn(
    m: Int,
    n: Int,
    lower: Boolean?,
    action: (column: Int, first: Int, rows: Int) -> Unit,
) {
    for (column in 0 until n) {
        val first = selectedRowStart(column, m, lower)
        val end = selectedRowEnd(column, m, lower)
        if (first < end) action(column, first, end - first)
    }
}

/** Destination rows from which a gathered coefficient column is measurably worth the pass it costs. */
internal const val DIRECT_GATHER_MINIMUM_ROWS: Int = 8

/** Round only reusable panels so shrinking windows can share storage across successive products. */
internal fun BufferPool?.scratchCapacity(size: Int): Int {
    if (this == null || size <= 1 || size > LARGEST_ROUNDED_SCRATCH) return size
    return (size - 1).takeHighestOneBit() shl 1
}

private const val LARGEST_ROUNDED_SCRATCH: Int = 1 shl 30

internal fun blockExtent(preferred: Int, tile: Int, extent: Int): Int {
    val whole = ((extent.toLong() + tile - 1) / tile * tile).coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
    val block = preferred / tile * tile
    return minOf(maxOf(block, tile), whole)
}
