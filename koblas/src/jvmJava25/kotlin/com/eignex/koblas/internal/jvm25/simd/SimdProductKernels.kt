@file:Suppress("LongParameterList")

package com.eignex.koblas.internal.jvm25.simd

import com.eignex.koblas.internal.kernels.*
import jdk.incubator.vector.DoubleVector

// Each broadcast serves two row vectors, and each left vector serves four columns. Zero padding lets partial
// columns use the full tile with fewer stores.
internal object SimdProductKernels : PackedProductKernels {
    override val id: String = "jvm-simd"

    private val SPECIES = SIMD_SPECIES
    private val LANE = SPECIES.length()

    private val ROWS = ROW_BLOCKS * LANE

    override val name: String = "simd-tile(${ROWS}x$TILE_COLUMNS)"

    override val tileRows: Int get() = ROWS

    override val tileColumns: Int get() = TILE_COLUMNS

    override fun implementationsFor(rows: Int, columns: Int, depth: Int): List<String> = when {
        rows <= 0 || columns <= 0 || depth <= 0 -> emptyList()
        rows < ROWS -> listOf(EDGE_NAME)
        rows % ROWS == 0 -> listOf(name)
        else -> listOf(name, EDGE_NAME)
    }

    override fun packsProduct(rows: Int, columns: Int, depth: Int): Boolean =
        packsProductByWork(rows, columns, depth, tileRows, tileColumns)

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
        // Apply beta once: branched tile writeback prevents keeping accumulators in registers.
        scaleProductWindow(beta, c, cOffset, ldc, rows, columns)
        if (depth <= 0) return
        var column = 0
        var bPanel = bOffset
        while (column < columns) {
            val presentColumns = if (TILE_COLUMNS < columns - column) TILE_COLUMNS else columns - column
            var row = 0
            var aPanel = aOffset
            while (row < rows) {
                val presentRows = if (ROWS < rows - row) ROWS else rows - row
                val target = cOffset + row + column * ldc
                if (presentRows == ROWS) {
                    tile(depth, packedA, aPanel, packedB, bPanel, alpha, c, target, ldc, presentColumns)
                } else {
                    edgeTile(
                        depth, packedA, aPanel, packedB, bPanel, alpha, c, target, ldc,
                        presentRows, presentColumns,
                    )
                }
                row += ROWS
                aPanel += aGroupStride
            }
            column += TILE_COLUMNS
            bPanel += bGroupStride
        }
    }

    private fun tile(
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
        var ap = aOffset
        var bp = bOffset
        var step = 0
        while (step < depth) {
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
            ap += ROWS
            bp += TILE_COLUMNS
            step++
        }
        storeColumn(c, cOffset, alpha, c00, c10)
        if (presentColumns > 1) storeColumn(c, cOffset + ldc, alpha, c01, c11)
        if (presentColumns > 2) storeColumn(c, cOffset + 2 * ldc, alpha, c02, c12)
        if (presentColumns > 3) storeColumn(c, cOffset + 3 * ldc, alpha, c03, c13)
    }

    // Partial rows use scalar stores because masked stores allocate on this JVM.
    private fun edgeTile(
        depth: Int,
        a: DoubleArray,
        aOffset: Int,
        b: DoubleArray,
        bOffset: Int,
        alpha: Double,
        c: DoubleArray,
        cOffset: Int,
        ldc: Int,
        presentRows: Int,
        presentColumns: Int,
    ) {
        for (column in 0 until presentColumns) {
            val target = cOffset + column * ldc
            for (row in 0 until presentRows) {
                var sum = 0.0
                var ap = aOffset + row
                var bp = bOffset + column
                var step = 0
                while (step < depth) {
                    sum += a[ap] * b[bp]
                    ap += ROWS
                    bp += TILE_COLUMNS
                    step++
                }
                c[target + row] += alpha * sum
            }
        }
    }

    // Inline both store helpers to keep vector arguments in registers even when the JIT refuses to inline.
    @Suppress("NOTHING_TO_INLINE")
    private inline fun storeColumn(c: DoubleArray, at: Int, alpha: Double, low: DoubleVector, high: DoubleVector) {
        store(c, at, alpha, low)
        store(c, at + LANE, alpha, high)
    }

    @Suppress("NOTHING_TO_INLINE")
    private inline fun store(c: DoubleArray, at: Int, alpha: Double, accumulated: DoubleVector) {
        DoubleVector.fromArray(SPECIES, c, at).add(accumulated.mul(alpha)).intoArray(c, at)
    }

    private const val ROW_BLOCKS = 2

    private const val TILE_COLUMNS = 4

    private const val EDGE_NAME = "scalar-tile-edge"
}
