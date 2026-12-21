@file:Suppress("LongParameterList") // a product block carries two packed panels, its extents and its scaling

package com.eignex.koblas.internal.jvm25.simd

import com.eignex.koblas.internal.kernels.*
import com.eignex.koblas.internal.scheduling.packLeftPanel
import jdk.incubator.vector.DoubleVector

/**
 * JVM Vector API product tiles with vectorized packing, row-strip edge handling, and scalar tails.
 *
 * On 4+ lane units (e.g. AVX2), a `2*LANE x 6` tile holds 12 vector accumulators plus 2 left vectors and
 * 1 broadcast coefficient (15 of 16 YMM registers). On 2-lane units (e.g. ARM64 NEON with 32 registers),
 * a `4*LANE x 4` tile holds 16 vector accumulators to saturate 4-pipe FMA units.
 *
 * Packed column groups have positive-zero padding, so partial columns use the full tile body with fewer
 * stores. Remainder rows first consume whole `LANE`-wide vector strips, leaving at most `LANE - 1` rows
 * for the scalar edge. [implementationsFor] reports both bodies when needed.
 */
internal object SimdProductKernels : PackedProductKernels {
    override val id: String = "jvm-simd"

    private val SPECIES = SIMD_SPECIES
    private val LANE = SPECIES.length()
    private val NARROW = LANE <= 2

    private val ROW_BLOCKS = if (NARROW) NARROW_ROW_BLOCKS else WIDE_ROW_BLOCKS
    private val ROWS = ROW_BLOCKS * LANE
    private val COLUMNS = if (NARROW) NARROW_TILE_COLUMNS else WIDE_TILE_COLUMNS

    /** Stored, for the reason [SimdPanelKernels] stores its own. */
    override val name: String = "simd-tile(${ROWS}x$COLUMNS)"

    override val tileRows: Int get() = ROWS

    override val tileColumns: Int get() = COLUMNS

    override fun implementationsFor(rows: Int, columns: Int, depth: Int): List<String> = when {
        rows <= 0 || columns <= 0 || depth <= 0 -> emptyList()
        rows < LANE -> listOf(EDGE_NAME)
        rows % LANE == 0 -> listOf(name)
        else -> listOf(name, EDGE_NAME)
    }

    override fun packsProduct(rows: Int, columns: Int, depth: Int): Boolean =
        packsProductByWork(rows, columns, depth, tileRows, tileColumns)

    override fun packPanel(
        source: DoubleArray,
        sourceOffset: Int,
        lda: Int,
        transpose: Boolean,
        rowStart: Int,
        depthStart: Int,
        rows: Int,
        depth: Int,
        destination: DoubleArray,
        destinationOffset: Int,
        group: Int,
    ) {
        if (rows <= 0 || depth <= 0) return
        if (!transpose && (group == LANE || group == 2 * LANE || group == 4 * LANE)) {
            val fullRows = rows - rows % group
            val target = when (group) {
                LANE -> packDirectOneVec(
                    source, sourceOffset, lda, rowStart, depthStart, fullRows, depth, destination, destinationOffset,
                )

                2 * LANE -> packDirectTwoVecs(
                    source, sourceOffset, lda, rowStart, depthStart, fullRows, depth, destination, destinationOffset,
                )

                else -> packDirectFourVecs(
                    source, sourceOffset, lda, rowStart, depthStart, fullRows, depth, destination, destinationOffset,
                )
            }
            val present = rows - fullRows
            if (present > 0) {
                packLeftPanel(
                    source, sourceOffset, lda, false, rowStart + fullRows, depthStart,
                    present, depth, destination, target, group,
                )
            }
            return
        }
        packLeftPanel(
            source, sourceOffset, lda, transpose, rowStart, depthStart, rows, depth, destination, destinationOffset,
            group,
        )
    }

    override fun productBlock(
        alpha: Double,
        packedA: DoubleArray,
        aOffset: Int,
        aGroupStride: Int,
        packedB: DoubleArray,
        bOffset: Int,
        bGroupStride: Int,
        rows: Int,
        columns: Int,
        depth: Int,
        beta: Double,
        c: DoubleArray,
        cOffset: Int,
        ldc: Int,
    ) {
        if (rows <= 0 || columns <= 0) return
        if (depth <= 0) {
            scaleWindow(beta, c, cOffset, ldc, rows, columns)
            return
        }
        val overwrite = beta == 0.0
        if (!overwrite && beta != 1.0) scaleWindow(beta, c, cOffset, ldc, rows, columns)
        var column = 0
        var bPanel = bOffset
        while (column < columns) {
            val presentColumns = if (COLUMNS < columns - column) COLUMNS else columns - column
            var row = 0
            var aPanel = aOffset
            while (row < rows) {
                val presentRows = if (ROWS < rows - row) ROWS else rows - row
                val target = cOffset + row + column * ldc
                if (presentRows == ROWS) {
                    if (NARROW) {
                        if (overwrite) {
                            tile4x4Overwrite(
                                depth, packedA, aPanel, packedB, bPanel, alpha, c, target, ldc, presentColumns,
                            )
                        } else {
                            tile4x4Accumulate(
                                depth, packedA, aPanel, packedB, bPanel, alpha, c, target, ldc, presentColumns,
                            )
                        }
                    } else {
                        if (overwrite) {
                            tile2x6Overwrite(
                                depth, packedA, aPanel, packedB, bPanel, alpha, c, target, ldc, presentColumns,
                            )
                        } else {
                            tile2x6Accumulate(
                                depth, packedA, aPanel, packedB, bPanel, alpha, c, target, ldc, presentColumns,
                            )
                        }
                    }
                } else {
                    partialRows(
                        depth, packedA, aPanel, packedB, bPanel, alpha, overwrite,
                        c, target, ldc, presentRows, presentColumns,
                    )
                }
                row += ROWS
                aPanel += aGroupStride
            }
            column += COLUMNS
            bPanel += bGroupStride
        }
    }

    private fun scaleWindow(beta: Double, c: DoubleArray, cOffset: Int, ldc: Int, rows: Int, columns: Int) {
        if (beta == 1.0) return
        if (beta == 0.0) {
            for (column in 0 until columns) {
                val at = cOffset + column * ldc
                c.fill(0.0, at, at + rows)
            }
            return
        }
        for (column in 0 until columns) {
            SimdVectorOps.scale(c, cOffset + column * ldc, beta, rows)
        }
    }

    /** Handles partial row tiles with full [LANE]-wide vector strips before the bounded scalar edge. */
    private fun partialRows(
        depth: Int,
        a: DoubleArray,
        aOffset: Int,
        b: DoubleArray,
        bOffset: Int,
        alpha: Double,
        overwrite: Boolean,
        c: DoubleArray,
        cOffset: Int,
        ldc: Int,
        presentRows: Int,
        presentColumns: Int,
    ) {
        var r = 0
        while (r + LANE <= presentRows) {
            if (NARROW) {
                if (overwrite) {
                    strip1x4Overwrite(depth, a, aOffset + r, b, bOffset, alpha, c, cOffset + r, ldc, presentColumns)
                } else {
                    strip1x4Accumulate(depth, a, aOffset + r, b, bOffset, alpha, c, cOffset + r, ldc, presentColumns)
                }
            } else {
                if (overwrite) {
                    strip1x6Overwrite(depth, a, aOffset + r, b, bOffset, alpha, c, cOffset + r, ldc, presentColumns)
                } else {
                    strip1x6Accumulate(depth, a, aOffset + r, b, bOffset, alpha, c, cOffset + r, ldc, presentColumns)
                }
            }
            r += LANE
        }
        if (r < presentRows) {
            edgeTile(
                depth, a, aOffset + r, b, bOffset, alpha, overwrite,
                c, cOffset + r, ldc, presentRows - r, presentColumns,
            )
        }
    }

    /** Two lane blocks by six columns: 12 accumulators + 2 left vectors + 1 broadcast = 15 YMM registers. */
    private fun tile2x6Accumulate(
        depth: Int,
        a: DoubleArray,
        aOffset: Int,
        b: DoubleArray,
        bOffset: Int,
        alpha: Double,
        c: DoubleArray,
        cOffset: Int,
        ldc: Int,
        presentColumns: Int,
    ) {
        var c00 = DoubleVector.zero(SPECIES)
        var c10 = DoubleVector.zero(SPECIES)
        var c01 = DoubleVector.zero(SPECIES)
        var c11 = DoubleVector.zero(SPECIES)
        var c02 = DoubleVector.zero(SPECIES)
        var c12 = DoubleVector.zero(SPECIES)
        var c03 = DoubleVector.zero(SPECIES)
        var c13 = DoubleVector.zero(SPECIES)
        var c04 = DoubleVector.zero(SPECIES)
        var c14 = DoubleVector.zero(SPECIES)
        var c05 = DoubleVector.zero(SPECIES)
        var c15 = DoubleVector.zero(SPECIES)
        var ap = aOffset
        var bp = bOffset
        var step = 0
        while (step + 2 <= depth) {
            var a0 = DoubleVector.fromArray(SPECIES, a, ap)
            var a1 = DoubleVector.fromArray(SPECIES, a, ap + LANE)
            var coefficient = DoubleVector.broadcast(SPECIES, b[bp])
            c00 = multiplyAdd(a0, coefficient, c00)
            c10 = multiplyAdd(a1, coefficient, c10)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + 1])
            c01 = multiplyAdd(a0, coefficient, c01)
            c11 = multiplyAdd(a1, coefficient, c11)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + 2])
            c02 = multiplyAdd(a0, coefficient, c02)
            c12 = multiplyAdd(a1, coefficient, c12)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + 3])
            c03 = multiplyAdd(a0, coefficient, c03)
            c13 = multiplyAdd(a1, coefficient, c13)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + 4])
            c04 = multiplyAdd(a0, coefficient, c04)
            c14 = multiplyAdd(a1, coefficient, c14)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + 5])
            c05 = multiplyAdd(a0, coefficient, c05)
            c15 = multiplyAdd(a1, coefficient, c15)
            a0 = DoubleVector.fromArray(SPECIES, a, ap + ROWS)
            a1 = DoubleVector.fromArray(SPECIES, a, ap + ROWS + LANE)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + WIDE_TILE_COLUMNS])
            c00 = multiplyAdd(a0, coefficient, c00)
            c10 = multiplyAdd(a1, coefficient, c10)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + WIDE_TILE_COLUMNS + 1])
            c01 = multiplyAdd(a0, coefficient, c01)
            c11 = multiplyAdd(a1, coefficient, c11)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + WIDE_TILE_COLUMNS + 2])
            c02 = multiplyAdd(a0, coefficient, c02)
            c12 = multiplyAdd(a1, coefficient, c12)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + WIDE_TILE_COLUMNS + 3])
            c03 = multiplyAdd(a0, coefficient, c03)
            c13 = multiplyAdd(a1, coefficient, c13)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + WIDE_TILE_COLUMNS + 4])
            c04 = multiplyAdd(a0, coefficient, c04)
            c14 = multiplyAdd(a1, coefficient, c14)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + WIDE_TILE_COLUMNS + 5])
            c05 = multiplyAdd(a0, coefficient, c05)
            c15 = multiplyAdd(a1, coefficient, c15)
            ap += 2 * ROWS
            bp += 2 * WIDE_TILE_COLUMNS
            step += 2
        }
        if (step < depth) {
            val a0 = DoubleVector.fromArray(SPECIES, a, ap)
            val a1 = DoubleVector.fromArray(SPECIES, a, ap + LANE)
            var coefficient = DoubleVector.broadcast(SPECIES, b[bp])
            c00 = multiplyAdd(a0, coefficient, c00)
            c10 = multiplyAdd(a1, coefficient, c10)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + 1])
            c01 = multiplyAdd(a0, coefficient, c01)
            c11 = multiplyAdd(a1, coefficient, c11)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + 2])
            c02 = multiplyAdd(a0, coefficient, c02)
            c12 = multiplyAdd(a1, coefficient, c12)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + 3])
            c03 = multiplyAdd(a0, coefficient, c03)
            c13 = multiplyAdd(a1, coefficient, c13)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + 4])
            c04 = multiplyAdd(a0, coefficient, c04)
            c14 = multiplyAdd(a1, coefficient, c14)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + 5])
            c05 = multiplyAdd(a0, coefficient, c05)
            c15 = multiplyAdd(a1, coefficient, c15)
        }
        val alphaVec = DoubleVector.broadcast(SPECIES, alpha)
        storeColumnAccumulate(c, cOffset, alphaVec, c00, c10)
        if (presentColumns > 1) storeColumnAccumulate(c, cOffset + ldc, alphaVec, c01, c11)
        if (presentColumns > 2) storeColumnAccumulate(c, cOffset + 2 * ldc, alphaVec, c02, c12)
        if (presentColumns > 3) storeColumnAccumulate(c, cOffset + 3 * ldc, alphaVec, c03, c13)
        if (presentColumns > 4) storeColumnAccumulate(c, cOffset + 4 * ldc, alphaVec, c04, c14)
        if (presentColumns > 5) storeColumnAccumulate(c, cOffset + 5 * ldc, alphaVec, c05, c15)
    }

    /** Zero-beta overwrite counterpart of [tile2x6Accumulate], avoiding all destination loads. */
    private fun tile2x6Overwrite(
        depth: Int,
        a: DoubleArray,
        aOffset: Int,
        b: DoubleArray,
        bOffset: Int,
        alpha: Double,
        c: DoubleArray,
        cOffset: Int,
        ldc: Int,
        presentColumns: Int,
    ) {
        var c00 = DoubleVector.zero(SPECIES)
        var c10 = DoubleVector.zero(SPECIES)
        var c01 = DoubleVector.zero(SPECIES)
        var c11 = DoubleVector.zero(SPECIES)
        var c02 = DoubleVector.zero(SPECIES)
        var c12 = DoubleVector.zero(SPECIES)
        var c03 = DoubleVector.zero(SPECIES)
        var c13 = DoubleVector.zero(SPECIES)
        var c04 = DoubleVector.zero(SPECIES)
        var c14 = DoubleVector.zero(SPECIES)
        var c05 = DoubleVector.zero(SPECIES)
        var c15 = DoubleVector.zero(SPECIES)
        var ap = aOffset
        var bp = bOffset
        var step = 0
        while (step + 2 <= depth) {
            var a0 = DoubleVector.fromArray(SPECIES, a, ap)
            var a1 = DoubleVector.fromArray(SPECIES, a, ap + LANE)
            var coefficient = DoubleVector.broadcast(SPECIES, b[bp])
            c00 = multiplyAdd(a0, coefficient, c00)
            c10 = multiplyAdd(a1, coefficient, c10)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + 1])
            c01 = multiplyAdd(a0, coefficient, c01)
            c11 = multiplyAdd(a1, coefficient, c11)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + 2])
            c02 = multiplyAdd(a0, coefficient, c02)
            c12 = multiplyAdd(a1, coefficient, c12)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + 3])
            c03 = multiplyAdd(a0, coefficient, c03)
            c13 = multiplyAdd(a1, coefficient, c13)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + 4])
            c04 = multiplyAdd(a0, coefficient, c04)
            c14 = multiplyAdd(a1, coefficient, c14)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + 5])
            c05 = multiplyAdd(a0, coefficient, c05)
            c15 = multiplyAdd(a1, coefficient, c15)
            a0 = DoubleVector.fromArray(SPECIES, a, ap + ROWS)
            a1 = DoubleVector.fromArray(SPECIES, a, ap + ROWS + LANE)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + WIDE_TILE_COLUMNS])
            c00 = multiplyAdd(a0, coefficient, c00)
            c10 = multiplyAdd(a1, coefficient, c10)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + WIDE_TILE_COLUMNS + 1])
            c01 = multiplyAdd(a0, coefficient, c01)
            c11 = multiplyAdd(a1, coefficient, c11)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + WIDE_TILE_COLUMNS + 2])
            c02 = multiplyAdd(a0, coefficient, c02)
            c12 = multiplyAdd(a1, coefficient, c12)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + WIDE_TILE_COLUMNS + 3])
            c03 = multiplyAdd(a0, coefficient, c03)
            c13 = multiplyAdd(a1, coefficient, c13)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + WIDE_TILE_COLUMNS + 4])
            c04 = multiplyAdd(a0, coefficient, c04)
            c14 = multiplyAdd(a1, coefficient, c14)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + WIDE_TILE_COLUMNS + 5])
            c05 = multiplyAdd(a0, coefficient, c05)
            c15 = multiplyAdd(a1, coefficient, c15)
            ap += 2 * ROWS
            bp += 2 * WIDE_TILE_COLUMNS
            step += 2
        }
        if (step < depth) {
            val a0 = DoubleVector.fromArray(SPECIES, a, ap)
            val a1 = DoubleVector.fromArray(SPECIES, a, ap + LANE)
            var coefficient = DoubleVector.broadcast(SPECIES, b[bp])
            c00 = multiplyAdd(a0, coefficient, c00)
            c10 = multiplyAdd(a1, coefficient, c10)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + 1])
            c01 = multiplyAdd(a0, coefficient, c01)
            c11 = multiplyAdd(a1, coefficient, c11)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + 2])
            c02 = multiplyAdd(a0, coefficient, c02)
            c12 = multiplyAdd(a1, coefficient, c12)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + 3])
            c03 = multiplyAdd(a0, coefficient, c03)
            c13 = multiplyAdd(a1, coefficient, c13)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + 4])
            c04 = multiplyAdd(a0, coefficient, c04)
            c14 = multiplyAdd(a1, coefficient, c14)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + 5])
            c05 = multiplyAdd(a0, coefficient, c05)
            c15 = multiplyAdd(a1, coefficient, c15)
        }
        val alphaVec = DoubleVector.broadcast(SPECIES, alpha)
        storeColumnOverwrite(c, cOffset, alphaVec, c00, c10)
        if (presentColumns > 1) storeColumnOverwrite(c, cOffset + ldc, alphaVec, c01, c11)
        if (presentColumns > 2) storeColumnOverwrite(c, cOffset + 2 * ldc, alphaVec, c02, c12)
        if (presentColumns > 3) storeColumnOverwrite(c, cOffset + 3 * ldc, alphaVec, c03, c13)
        if (presentColumns > 4) storeColumnOverwrite(c, cOffset + 4 * ldc, alphaVec, c04, c14)
        if (presentColumns > 5) storeColumnOverwrite(c, cOffset + 5 * ldc, alphaVec, c05, c15)
    }

    /** Four lane blocks by four columns for narrow 2-lane units (16 accumulators saturate 4-pipe FMA). */
    private fun tile4x4Accumulate(
        depth: Int,
        a: DoubleArray,
        aOffset: Int,
        b: DoubleArray,
        bOffset: Int,
        alpha: Double,
        c: DoubleArray,
        cOffset: Int,
        ldc: Int,
        presentColumns: Int,
    ) {
        var c00 = DoubleVector.zero(SPECIES)
        var c10 = DoubleVector.zero(SPECIES)
        var c20 = DoubleVector.zero(SPECIES)
        var c30 = DoubleVector.zero(SPECIES)
        var c01 = DoubleVector.zero(SPECIES)
        var c11 = DoubleVector.zero(SPECIES)
        var c21 = DoubleVector.zero(SPECIES)
        var c31 = DoubleVector.zero(SPECIES)
        var c02 = DoubleVector.zero(SPECIES)
        var c12 = DoubleVector.zero(SPECIES)
        var c22 = DoubleVector.zero(SPECIES)
        var c32 = DoubleVector.zero(SPECIES)
        var c03 = DoubleVector.zero(SPECIES)
        var c13 = DoubleVector.zero(SPECIES)
        var c23 = DoubleVector.zero(SPECIES)
        var c33 = DoubleVector.zero(SPECIES)
        var ap = aOffset
        var bp = bOffset
        var step = 0
        while (step < depth) {
            val a0 = DoubleVector.fromArray(SPECIES, a, ap)
            val a1 = DoubleVector.fromArray(SPECIES, a, ap + LANE)
            val a2 = DoubleVector.fromArray(SPECIES, a, ap + 2 * LANE)
            val a3 = DoubleVector.fromArray(SPECIES, a, ap + 3 * LANE)
            var coefficient = DoubleVector.broadcast(SPECIES, b[bp])
            c00 = multiplyAdd(a0, coefficient, c00)
            c10 = multiplyAdd(a1, coefficient, c10)
            c20 = multiplyAdd(a2, coefficient, c20)
            c30 = multiplyAdd(a3, coefficient, c30)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + 1])
            c01 = multiplyAdd(a0, coefficient, c01)
            c11 = multiplyAdd(a1, coefficient, c11)
            c21 = multiplyAdd(a2, coefficient, c21)
            c31 = multiplyAdd(a3, coefficient, c31)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + 2])
            c02 = multiplyAdd(a0, coefficient, c02)
            c12 = multiplyAdd(a1, coefficient, c12)
            c22 = multiplyAdd(a2, coefficient, c22)
            c32 = multiplyAdd(a3, coefficient, c32)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + 3])
            c03 = multiplyAdd(a0, coefficient, c03)
            c13 = multiplyAdd(a1, coefficient, c13)
            c23 = multiplyAdd(a2, coefficient, c23)
            c33 = multiplyAdd(a3, coefficient, c33)
            ap += ROWS
            bp += NARROW_TILE_COLUMNS
            step++
        }
        val alphaVec = DoubleVector.broadcast(SPECIES, alpha)
        storeQuadAccumulate(c, cOffset, alphaVec, c00, c10, c20, c30)
        if (presentColumns > 1) storeQuadAccumulate(c, cOffset + ldc, alphaVec, c01, c11, c21, c31)
        if (presentColumns > 2) storeQuadAccumulate(c, cOffset + 2 * ldc, alphaVec, c02, c12, c22, c32)
        if (presentColumns > 3) storeQuadAccumulate(c, cOffset + 3 * ldc, alphaVec, c03, c13, c23, c33)
    }

    /** Zero-beta overwrite counterpart of [tile4x4Accumulate]. */
    private fun tile4x4Overwrite(
        depth: Int,
        a: DoubleArray,
        aOffset: Int,
        b: DoubleArray,
        bOffset: Int,
        alpha: Double,
        c: DoubleArray,
        cOffset: Int,
        ldc: Int,
        presentColumns: Int,
    ) {
        var c00 = DoubleVector.zero(SPECIES)
        var c10 = DoubleVector.zero(SPECIES)
        var c20 = DoubleVector.zero(SPECIES)
        var c30 = DoubleVector.zero(SPECIES)
        var c01 = DoubleVector.zero(SPECIES)
        var c11 = DoubleVector.zero(SPECIES)
        var c21 = DoubleVector.zero(SPECIES)
        var c31 = DoubleVector.zero(SPECIES)
        var c02 = DoubleVector.zero(SPECIES)
        var c12 = DoubleVector.zero(SPECIES)
        var c22 = DoubleVector.zero(SPECIES)
        var c32 = DoubleVector.zero(SPECIES)
        var c03 = DoubleVector.zero(SPECIES)
        var c13 = DoubleVector.zero(SPECIES)
        var c23 = DoubleVector.zero(SPECIES)
        var c33 = DoubleVector.zero(SPECIES)
        var ap = aOffset
        var bp = bOffset
        var step = 0
        while (step < depth) {
            val a0 = DoubleVector.fromArray(SPECIES, a, ap)
            val a1 = DoubleVector.fromArray(SPECIES, a, ap + LANE)
            val a2 = DoubleVector.fromArray(SPECIES, a, ap + 2 * LANE)
            val a3 = DoubleVector.fromArray(SPECIES, a, ap + 3 * LANE)
            var coefficient = DoubleVector.broadcast(SPECIES, b[bp])
            c00 = multiplyAdd(a0, coefficient, c00)
            c10 = multiplyAdd(a1, coefficient, c10)
            c20 = multiplyAdd(a2, coefficient, c20)
            c30 = multiplyAdd(a3, coefficient, c30)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + 1])
            c01 = multiplyAdd(a0, coefficient, c01)
            c11 = multiplyAdd(a1, coefficient, c11)
            c21 = multiplyAdd(a2, coefficient, c21)
            c31 = multiplyAdd(a3, coefficient, c31)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + 2])
            c02 = multiplyAdd(a0, coefficient, c02)
            c12 = multiplyAdd(a1, coefficient, c12)
            c22 = multiplyAdd(a2, coefficient, c22)
            c32 = multiplyAdd(a3, coefficient, c32)
            coefficient = DoubleVector.broadcast(SPECIES, b[bp + 3])
            c03 = multiplyAdd(a0, coefficient, c03)
            c13 = multiplyAdd(a1, coefficient, c13)
            c23 = multiplyAdd(a2, coefficient, c23)
            c33 = multiplyAdd(a3, coefficient, c33)
            ap += ROWS
            bp += NARROW_TILE_COLUMNS
            step++
        }
        val alphaVec = DoubleVector.broadcast(SPECIES, alpha)
        storeQuadOverwrite(c, cOffset, alphaVec, c00, c10, c20, c30)
        if (presentColumns > 1) storeQuadOverwrite(c, cOffset + ldc, alphaVec, c01, c11, c21, c31)
        if (presentColumns > 2) storeQuadOverwrite(c, cOffset + 2 * ldc, alphaVec, c02, c12, c22, c32)
        if (presentColumns > 3) storeQuadOverwrite(c, cOffset + 3 * ldc, alphaVec, c03, c13, c23, c33)
    }

    private fun strip1x6Accumulate(
        depth: Int,
        a: DoubleArray,
        aOffset: Int,
        b: DoubleArray,
        bOffset: Int,
        alpha: Double,
        c: DoubleArray,
        cOffset: Int,
        ldc: Int,
        presentColumns: Int,
    ) {
        var c0 = DoubleVector.zero(SPECIES)
        var c1 = DoubleVector.zero(SPECIES)
        var c2 = DoubleVector.zero(SPECIES)
        var c3 = DoubleVector.zero(SPECIES)
        var c4 = DoubleVector.zero(SPECIES)
        var c5 = DoubleVector.zero(SPECIES)
        var ap = aOffset
        var bp = bOffset
        var step = 0
        while (step < depth) {
            val a0 = DoubleVector.fromArray(SPECIES, a, ap)
            c0 = multiplyAdd(a0, DoubleVector.broadcast(SPECIES, b[bp]), c0)
            c1 = multiplyAdd(a0, DoubleVector.broadcast(SPECIES, b[bp + 1]), c1)
            c2 = multiplyAdd(a0, DoubleVector.broadcast(SPECIES, b[bp + 2]), c2)
            c3 = multiplyAdd(a0, DoubleVector.broadcast(SPECIES, b[bp + 3]), c3)
            c4 = multiplyAdd(a0, DoubleVector.broadcast(SPECIES, b[bp + 4]), c4)
            c5 = multiplyAdd(a0, DoubleVector.broadcast(SPECIES, b[bp + 5]), c5)
            ap += ROWS
            bp += WIDE_TILE_COLUMNS
            step++
        }
        val alphaVec = DoubleVector.broadcast(SPECIES, alpha)
        storeAccumulate(c, cOffset, alphaVec, c0)
        if (presentColumns > 1) storeAccumulate(c, cOffset + ldc, alphaVec, c1)
        if (presentColumns > 2) storeAccumulate(c, cOffset + 2 * ldc, alphaVec, c2)
        if (presentColumns > 3) storeAccumulate(c, cOffset + 3 * ldc, alphaVec, c3)
        if (presentColumns > 4) storeAccumulate(c, cOffset + 4 * ldc, alphaVec, c4)
        if (presentColumns > 5) storeAccumulate(c, cOffset + 5 * ldc, alphaVec, c5)
    }

    private fun strip1x6Overwrite(
        depth: Int,
        a: DoubleArray,
        aOffset: Int,
        b: DoubleArray,
        bOffset: Int,
        alpha: Double,
        c: DoubleArray,
        cOffset: Int,
        ldc: Int,
        presentColumns: Int,
    ) {
        var c0 = DoubleVector.zero(SPECIES)
        var c1 = DoubleVector.zero(SPECIES)
        var c2 = DoubleVector.zero(SPECIES)
        var c3 = DoubleVector.zero(SPECIES)
        var c4 = DoubleVector.zero(SPECIES)
        var c5 = DoubleVector.zero(SPECIES)
        var ap = aOffset
        var bp = bOffset
        var step = 0
        while (step < depth) {
            val a0 = DoubleVector.fromArray(SPECIES, a, ap)
            c0 = multiplyAdd(a0, DoubleVector.broadcast(SPECIES, b[bp]), c0)
            c1 = multiplyAdd(a0, DoubleVector.broadcast(SPECIES, b[bp + 1]), c1)
            c2 = multiplyAdd(a0, DoubleVector.broadcast(SPECIES, b[bp + 2]), c2)
            c3 = multiplyAdd(a0, DoubleVector.broadcast(SPECIES, b[bp + 3]), c3)
            c4 = multiplyAdd(a0, DoubleVector.broadcast(SPECIES, b[bp + 4]), c4)
            c5 = multiplyAdd(a0, DoubleVector.broadcast(SPECIES, b[bp + 5]), c5)
            ap += ROWS
            bp += WIDE_TILE_COLUMNS
            step++
        }
        val alphaVec = DoubleVector.broadcast(SPECIES, alpha)
        storeOverwrite(c, cOffset, alphaVec, c0)
        if (presentColumns > 1) storeOverwrite(c, cOffset + ldc, alphaVec, c1)
        if (presentColumns > 2) storeOverwrite(c, cOffset + 2 * ldc, alphaVec, c2)
        if (presentColumns > 3) storeOverwrite(c, cOffset + 3 * ldc, alphaVec, c3)
        if (presentColumns > 4) storeOverwrite(c, cOffset + 4 * ldc, alphaVec, c4)
        if (presentColumns > 5) storeOverwrite(c, cOffset + 5 * ldc, alphaVec, c5)
    }

    private fun strip1x4Accumulate(
        depth: Int,
        a: DoubleArray,
        aOffset: Int,
        b: DoubleArray,
        bOffset: Int,
        alpha: Double,
        c: DoubleArray,
        cOffset: Int,
        ldc: Int,
        presentColumns: Int,
    ) {
        var c0 = DoubleVector.zero(SPECIES)
        var c1 = DoubleVector.zero(SPECIES)
        var c2 = DoubleVector.zero(SPECIES)
        var c3 = DoubleVector.zero(SPECIES)
        var ap = aOffset
        var bp = bOffset
        var step = 0
        while (step < depth) {
            val a0 = DoubleVector.fromArray(SPECIES, a, ap)
            c0 = multiplyAdd(a0, DoubleVector.broadcast(SPECIES, b[bp]), c0)
            c1 = multiplyAdd(a0, DoubleVector.broadcast(SPECIES, b[bp + 1]), c1)
            c2 = multiplyAdd(a0, DoubleVector.broadcast(SPECIES, b[bp + 2]), c2)
            c3 = multiplyAdd(a0, DoubleVector.broadcast(SPECIES, b[bp + 3]), c3)
            ap += ROWS
            bp += NARROW_TILE_COLUMNS
            step++
        }
        val alphaVec = DoubleVector.broadcast(SPECIES, alpha)
        storeAccumulate(c, cOffset, alphaVec, c0)
        if (presentColumns > 1) storeAccumulate(c, cOffset + ldc, alphaVec, c1)
        if (presentColumns > 2) storeAccumulate(c, cOffset + 2 * ldc, alphaVec, c2)
        if (presentColumns > 3) storeAccumulate(c, cOffset + 3 * ldc, alphaVec, c3)
    }

    private fun strip1x4Overwrite(
        depth: Int,
        a: DoubleArray,
        aOffset: Int,
        b: DoubleArray,
        bOffset: Int,
        alpha: Double,
        c: DoubleArray,
        cOffset: Int,
        ldc: Int,
        presentColumns: Int,
    ) {
        var c0 = DoubleVector.zero(SPECIES)
        var c1 = DoubleVector.zero(SPECIES)
        var c2 = DoubleVector.zero(SPECIES)
        var c3 = DoubleVector.zero(SPECIES)
        var ap = aOffset
        var bp = bOffset
        var step = 0
        while (step < depth) {
            val a0 = DoubleVector.fromArray(SPECIES, a, ap)
            c0 = multiplyAdd(a0, DoubleVector.broadcast(SPECIES, b[bp]), c0)
            c1 = multiplyAdd(a0, DoubleVector.broadcast(SPECIES, b[bp + 1]), c1)
            c2 = multiplyAdd(a0, DoubleVector.broadcast(SPECIES, b[bp + 2]), c2)
            c3 = multiplyAdd(a0, DoubleVector.broadcast(SPECIES, b[bp + 3]), c3)
            ap += ROWS
            bp += NARROW_TILE_COLUMNS
            step++
        }
        val alphaVec = DoubleVector.broadcast(SPECIES, alpha)
        storeOverwrite(c, cOffset, alphaVec, c0)
        if (presentColumns > 1) storeOverwrite(c, cOffset + ldc, alphaVec, c1)
        if (presentColumns > 2) storeOverwrite(c, cOffset + 2 * ldc, alphaVec, c2)
        if (presentColumns > 3) storeOverwrite(c, cOffset + 3 * ldc, alphaVec, c3)
    }

    /** Scalar row edge bounded by [LANE] - 1 rows, unrolled 4x across depth to hide add latency. */
    private fun edgeTile(
        depth: Int,
        a: DoubleArray,
        aOffset: Int,
        b: DoubleArray,
        bOffset: Int,
        alpha: Double,
        overwrite: Boolean,
        c: DoubleArray,
        cOffset: Int,
        ldc: Int,
        presentRows: Int,
        presentColumns: Int,
    ) {
        val aStep = ROWS
        val bStep = COLUMNS
        for (column in 0 until presentColumns) {
            val target = cOffset + column * ldc
            for (row in 0 until presentRows) {
                var s0 = 0.0
                var s1 = 0.0
                var s2 = 0.0
                var s3 = 0.0
                var ap = aOffset + row
                var bp = bOffset + column
                var step = 0
                while (step + 4 <= depth) {
                    s0 += a[ap] * b[bp]
                    s1 += a[ap + aStep] * b[bp + bStep]
                    s2 += a[ap + 2 * aStep] * b[bp + 2 * bStep]
                    s3 += a[ap + 3 * aStep] * b[bp + 3 * bStep]
                    ap += 4 * aStep
                    bp += 4 * bStep
                    step += 4
                }
                while (step < depth) {
                    s0 += a[ap] * b[bp]
                    ap += aStep
                    bp += bStep
                    step++
                }
                val product = alpha * ((s0 + s1) + (s2 + s3))
                if (overwrite) c[target + row] = product else c[target + row] += product
            }
        }
    }

    private fun packDirectOneVec(
        source: DoubleArray,
        sourceOffset: Int,
        lda: Int,
        rowStart: Int,
        depthStart: Int,
        fullRows: Int,
        depth: Int,
        destination: DoubleArray,
        destinationOffset: Int,
    ): Int {
        var target = destinationOffset
        var row = 0
        while (row < fullRows) {
            var base = sourceOffset + rowStart + row + depthStart * lda
            var step = 0
            while (step < depth) {
                DoubleVector.fromArray(SPECIES, source, base).intoArray(destination, target)
                target += LANE
                base += lda
                step++
            }
            row += LANE
        }
        return target
    }

    private fun packDirectTwoVecs(
        source: DoubleArray,
        sourceOffset: Int,
        lda: Int,
        rowStart: Int,
        depthStart: Int,
        fullRows: Int,
        depth: Int,
        destination: DoubleArray,
        destinationOffset: Int,
    ): Int {
        val group = 2 * LANE
        var target = destinationOffset
        var row = 0
        while (row < fullRows) {
            var base = sourceOffset + rowStart + row + depthStart * lda
            var step = 0
            while (step < depth) {
                DoubleVector.fromArray(SPECIES, source, base).intoArray(destination, target)
                DoubleVector.fromArray(SPECIES, source, base + LANE).intoArray(destination, target + LANE)
                target += group
                base += lda
                step++
            }
            row += group
        }
        return target
    }

    private fun packDirectFourVecs(
        source: DoubleArray,
        sourceOffset: Int,
        lda: Int,
        rowStart: Int,
        depthStart: Int,
        fullRows: Int,
        depth: Int,
        destination: DoubleArray,
        destinationOffset: Int,
    ): Int {
        val group = 4 * LANE
        var target = destinationOffset
        var row = 0
        while (row < fullRows) {
            var base = sourceOffset + rowStart + row + depthStart * lda
            var step = 0
            while (step < depth) {
                DoubleVector.fromArray(SPECIES, source, base).intoArray(destination, target)
                DoubleVector.fromArray(SPECIES, source, base + LANE).intoArray(destination, target + LANE)
                DoubleVector.fromArray(SPECIES, source, base + 2 * LANE).intoArray(destination, target + 2 * LANE)
                DoubleVector.fromArray(SPECIES, source, base + 3 * LANE).intoArray(destination, target + 3 * LANE)
                target += group
                base += lda
                step++
            }
            row += group
        }
        return target
    }

    /** Inline to keep [DoubleVector] arguments in registers rather than materializing heap objects. */
    @Suppress("NOTHING_TO_INLINE")
    private inline fun storeColumnAccumulate(
        c: DoubleArray,
        at: Int,
        alphaVec: DoubleVector,
        low: DoubleVector,
        high: DoubleVector,
    ) {
        storeAccumulate(c, at, alphaVec, low)
        storeAccumulate(c, at + LANE, alphaVec, high)
    }

    /** Inline to keep [DoubleVector] arguments in registers rather than materializing heap objects. */
    @Suppress("NOTHING_TO_INLINE")
    private inline fun storeColumnOverwrite(
        c: DoubleArray,
        at: Int,
        alphaVec: DoubleVector,
        low: DoubleVector,
        high: DoubleVector,
    ) {
        storeOverwrite(c, at, alphaVec, low)
        storeOverwrite(c, at + LANE, alphaVec, high)
    }

    /** Inline to keep [DoubleVector] arguments in registers rather than materializing heap objects. */
    @Suppress("NOTHING_TO_INLINE")
    private inline fun storeQuadAccumulate(
        c: DoubleArray,
        at: Int,
        alphaVec: DoubleVector,
        v0: DoubleVector,
        v1: DoubleVector,
        v2: DoubleVector,
        v3: DoubleVector,
    ) {
        storeAccumulate(c, at, alphaVec, v0)
        storeAccumulate(c, at + LANE, alphaVec, v1)
        storeAccumulate(c, at + 2 * LANE, alphaVec, v2)
        storeAccumulate(c, at + 3 * LANE, alphaVec, v3)
    }

    /** Inline to keep [DoubleVector] arguments in registers rather than materializing heap objects. */
    @Suppress("NOTHING_TO_INLINE")
    private inline fun storeQuadOverwrite(
        c: DoubleArray,
        at: Int,
        alphaVec: DoubleVector,
        v0: DoubleVector,
        v1: DoubleVector,
        v2: DoubleVector,
        v3: DoubleVector,
    ) {
        storeOverwrite(c, at, alphaVec, v0)
        storeOverwrite(c, at + LANE, alphaVec, v1)
        storeOverwrite(c, at + 2 * LANE, alphaVec, v2)
        storeOverwrite(c, at + 3 * LANE, alphaVec, v3)
    }

    /** `c += alpha · accumulated` over one lane block; inline keeps vector arguments in registers. */
    @Suppress("NOTHING_TO_INLINE")
    private inline fun storeAccumulate(c: DoubleArray, at: Int, alphaVec: DoubleVector, accumulated: DoubleVector) {
        multiplyAdd(accumulated, alphaVec, DoubleVector.fromArray(SPECIES, c, at)).intoArray(c, at)
    }

    /** `c = alpha · accumulated` over one lane block without reading the destination. */
    @Suppress("NOTHING_TO_INLINE")
    private inline fun storeOverwrite(c: DoubleArray, at: Int, alphaVec: DoubleVector, accumulated: DoubleVector) {
        accumulated.mul(alphaVec).intoArray(c, at)
    }

    private const val WIDE_ROW_BLOCKS = 2
    private const val WIDE_TILE_COLUMNS = 6
    private const val NARROW_ROW_BLOCKS = 4
    private const val NARROW_TILE_COLUMNS = 4
    private const val EDGE_NAME = "scalar-tile-edge"
}
