@file:Suppress("TooManyFunctions", "LongParameterList") // the CBLAS double-precision surface

package com.eignex.koblas.internal.jvm25.host

import com.eignex.koblas.Vendor
import com.eignex.koblas.internal.engine.EngineImplementation
import com.eignex.koblas.internal.host.*
import java.lang.foreign.Arena
import java.lang.invoke.MethodHandle

/**
 * A vendor BLAS reached through `java.lang.foreign`.
 *
 * Exported handles are bound once at construction into an immutable table so concurrent calls share no
 * mutable state. Each call opens a confined arena, copies its operands in, makes one non-critical downcall,
 * copies its outputs back, and closes the arena on the way out including on an exception.
 */
internal class JvmVendorBlas(private val library: JvmVendorLibrary) : HostBlas {
    override fun minimumLength(implementation: EngineImplementation): Int = 1

    override val vendor: Vendor get() = library.vendor
    override val libraryPath: String get() = library.resolvedFile
    override val version: String get() = library.version
    override val threadEvidence: ThreadEvidence get() = library.threadEvidence

    private val handles: Array<MethodHandle?> = Array(EngineImplementation.entries.size) { i ->
        val op = EngineImplementation.entries[i]
        library.handleOrNull(op.entryPoint, descriptorFor(op))
    }

    override val implementations: Set<EngineImplementation> =
        EngineImplementation.entries.filterTo(LinkedHashSet()) { handles[it.ordinal] != null }

    private fun handle(operation: EngineImplementation): MethodHandle {
        val exported = handles[operation.ordinal]
            ?: throw UnsupportedOperationException("${operation.entryPoint} is not exported by ${vendor.vendorName}")
        library.holdCallingThread()
        return exported
    }

    // Level 1

    override fun dot(
        a: DoubleArray,
        aOff: Int,
        b: DoubleArray,
        bOff: Int,
        len: Int,
        aStride: Int,
        bStride: Int,
    ): Double {
        if (len == 0) return 0.0
        return Arena.ofConfined().use { arena ->
            val nx = arena.stageVectorSegment(a, aOff, len, aStride)
            val ny = arena.stageVectorSegment(b, bOff, len, bStride)
            handle(EngineImplementation.Dot).invokeExact(
                len, nx, packedIncrement(len, aStride), ny, packedIncrement(len, bStride),
            ) as Double
        }
    }

    override fun nrm2(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Double =
        reduce(EngineImplementation.Nrm2, v, vOff, len, vStride)

    override fun asum(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Double =
        reduce(EngineImplementation.Asum, v, vOff, len, vStride)

    private fun reduce(operation: EngineImplementation, v: DoubleArray, vOff: Int, len: Int, vStride: Int): Double {
        if (len == 0) return 0.0
        return Arena.ofConfined().use { arena ->
            val nx = arena.stageVectorSegment(v, vOff, len, vStride)
            handle(operation).invokeExact(len, nx, 1) as Double
        }
    }

    override fun iamax(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Int {
        if (len == 0) return -1
        return Arena.ofConfined().use { arena ->
            val nx = arena.stageVectorSegment(v, vOff, len, vStride)
            val found = handle(EngineImplementation.Iamax).invokeExact(len, nx, 1) as Int
            if (vStride >= 0) found else len - 1 - found
        }
    }

    override fun axpy(
        y: DoubleArray,
        yOff: Int,
        alpha: Double,
        x: DoubleArray,
        xOff: Int,
        len: Int,
        yStride: Int,
        xStride: Int,
    ) {
        if (len == 0) return
        Arena.ofConfined().use { arena ->
            val nx = arena.stageVectorSegment(x, xOff, len, xStride)
            val ny = arena.stageVector(y, yOff, len, yStride)
            handle(EngineImplementation.Axpy)
                .invokeExact(len, alpha, nx, packedIncrement(len, xStride), ny.segment, ny.increment)
            ny.writeBack()
        }
    }

    override fun scale(v: DoubleArray, vOff: Int, alpha: Double, len: Int, vStride: Int) {
        if (len == 0) return
        Arena.ofConfined().use { arena ->
            val nx = arena.stageVector(v, vOff, len, vStride)
            handle(EngineImplementation.Scale).invokeExact(len, alpha, nx.segment, 1)
            nx.writeBack()
        }
    }

    override fun copy(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int, len: Int, aStride: Int, bStride: Int) =
        pair(EngineImplementation.Copy, a, aOff, b, bOff, len, aStride, bStride, exchange = false)

    override fun swap(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int, len: Int, aStride: Int, bStride: Int) =
        pair(EngineImplementation.Swap, a, aOff, b, bOff, len, aStride, bStride, exchange = true)

    private fun pair(
        operation: EngineImplementation,
        a: DoubleArray,
        aOff: Int,
        b: DoubleArray,
        bOff: Int,
        len: Int,
        aStride: Int,
        bStride: Int,
        exchange: Boolean,
    ) {
        if (len == 0) return
        Arena.ofConfined().use { arena ->
            if (exchange) {
                val nx = arena.stageVector(a, aOff, len, aStride)
                val ny = arena.stageVector(b, bOff, len, bStride)
                handle(operation).invokeExact(len, nx.segment, nx.increment, ny.segment, ny.increment)
                nx.writeBack()
                ny.writeBack()
            } else {
                val nx = arena.stageVectorSegment(a, aOff, len, aStride)
                val ny = arena.stageVector(b, bOff, len, bStride, read = false)
                handle(operation).invokeExact(len, nx, packedIncrement(len, aStride), ny.segment, ny.increment)
                ny.writeBack()
            }
        }
    }

    override fun rot(
        x: DoubleArray,
        xOff: Int,
        y: DoubleArray,
        yOff: Int,
        len: Int,
        c: Double,
        s: Double,
        xStride: Int,
        yStride: Int,
    ) {
        if (len == 0) return
        Arena.ofConfined().use { arena ->
            val nx = arena.stageVector(x, xOff, len, xStride)
            val ny = arena.stageVector(y, yOff, len, yStride)
            handle(EngineImplementation.Rot)
                .invokeExact(len, nx.segment, nx.increment, ny.segment, ny.increment, c, s)
            nx.writeBack()
            ny.writeBack()
        }
    }

    // Level 2

    override fun cblasGemv(
        alpha: Double,
        a: DoubleArray,
        aOffset: Int,
        rows: Int,
        columns: Int,
        lda: Int,
        transpose: Boolean,
        x: DoubleArray,
        xOffset: Int,
        xStride: Int,
        beta: Double,
        y: DoubleArray,
        yOffset: Int,
        yStride: Int,
    ) {
        val xSize = if (transpose) rows else columns
        val ySize = if (transpose) columns else rows
        Arena.ofConfined().use { arena ->
            val na = arena.stageMatrixSegment(a, aOffset, rows, columns, lda)
            val nx = arena.stageVectorSegment(x, xOffset, xSize, xStride)
            val ny = arena.stageVector(y, yOffset, ySize, yStride, read = beta != 0.0)
            handle(EngineImplementation.Gemv).invokeExact(
                Cblas.COL_MAJOR, transposeFor(transpose), rows, columns, alpha,
                na, maxOf(1, rows), nx, packedIncrement(xSize, xStride), beta, ny.segment, ny.increment,
            )
            ny.writeBack()
        }
    }

    override fun cblasSymv(
        alpha: Double,
        a: DoubleArray,
        aOffset: Int,
        order: Int,
        lda: Int,
        lower: Boolean,
        x: DoubleArray,
        xOffset: Int,
        xStride: Int,
        beta: Double,
        y: DoubleArray,
        yOffset: Int,
        yStride: Int,
    ) {
        Arena.ofConfined().use { arena ->
            val na = arena.stageMatrixSegment(a, aOffset, order, order, lda, lower = lower)
            val nx = arena.stageVectorSegment(x, xOffset, order, xStride)
            val ny = arena.stageVector(y, yOffset, order, yStride, read = beta != 0.0)
            handle(EngineImplementation.Symv).invokeExact(
                Cblas.COL_MAJOR, uploFor(lower), order, alpha,
                na, maxOf(1, order), nx, packedIncrement(order, xStride), beta, ny.segment, ny.increment,
            )
            ny.writeBack()
        }
    }

    override fun cblasGer(
        alpha: Double,
        x: DoubleArray,
        xOffset: Int,
        xStride: Int,
        y: DoubleArray,
        yOffset: Int,
        yStride: Int,
        a: DoubleArray,
        aOffset: Int,
        rows: Int,
        columns: Int,
        lda: Int,
    ) {
        Arena.ofConfined().use { arena ->
            val na = arena.stageMatrix(a, aOffset, rows, columns, lda)
            val nx = arena.stageVectorSegment(x, xOffset, rows, xStride)
            val ny = arena.stageVectorSegment(y, yOffset, columns, yStride)
            handle(EngineImplementation.Ger).invokeExact(
                Cblas.COL_MAJOR, rows, columns, alpha,
                nx, packedIncrement(rows, xStride), ny, packedIncrement(columns, yStride),
                na.segment, na.leadingDimension,
            )
            na.writeBack()
        }
    }

    override fun cblasSyr(
        alpha: Double,
        x: DoubleArray,
        xOffset: Int,
        xStride: Int,
        a: DoubleArray,
        aOffset: Int,
        order: Int,
        lda: Int,
        lower: Boolean,
    ) {
        Arena.ofConfined().use { arena ->
            val na = arena.stageMatrix(a, aOffset, order, order, lda, lower = lower)
            val nx = arena.stageVectorSegment(x, xOffset, order, xStride)
            handle(EngineImplementation.Syr).invokeExact(
                Cblas.COL_MAJOR, uploFor(lower), order, alpha,
                nx, packedIncrement(order, xStride), na.segment, na.leadingDimension,
            )
            na.writeBack()
        }
    }

    override fun cblasSyr2(
        alpha: Double,
        x: DoubleArray,
        xOffset: Int,
        xStride: Int,
        y: DoubleArray,
        yOffset: Int,
        yStride: Int,
        a: DoubleArray,
        aOffset: Int,
        order: Int,
        lda: Int,
        lower: Boolean,
    ) {
        Arena.ofConfined().use { arena ->
            val na = arena.stageMatrix(a, aOffset, order, order, lda, lower = lower)
            val nx = arena.stageVectorSegment(x, xOffset, order, xStride)
            val ny = arena.stageVectorSegment(y, yOffset, order, yStride)
            handle(EngineImplementation.Syr2).invokeExact(
                Cblas.COL_MAJOR, uploFor(lower), order, alpha,
                nx, packedIncrement(order, xStride), ny, packedIncrement(order, yStride),
                na.segment, na.leadingDimension,
            )
            na.writeBack()
        }
    }

    override fun cblasTriangularVector(
        operation: EngineImplementation,
        a: DoubleArray,
        aOffset: Int,
        order: Int,
        lda: Int,
        lower: Boolean,
        unitDiag: Boolean,
        transpose: Boolean,
        x: DoubleArray,
        xOffset: Int,
        xStride: Int,
    ) {
        Arena.ofConfined().use { arena ->
            val na = arena.stageMatrixSegment(a, aOffset, order, order, lda, lower = lower, unitDiag = unitDiag)
            val nx = arena.stageVector(x, xOffset, order, xStride)
            handle(operation).invokeExact(
                Cblas.COL_MAJOR, uploFor(lower), transposeFor(transpose), diagFor(unitDiag),
                order, na, maxOf(1, order), nx.segment, nx.increment,
            )
            nx.writeBack()
        }
    }

    // Level 3

    override fun cblasGemm(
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
        m: Int,
        n: Int,
        k: Int,
        ldc: Int,
        lower: Boolean?,
    ) {
        val aRows = if (transposeA) k else m
        val aCols = if (transposeA) m else k
        val bRows = if (transposeB) n else k
        val bCols = if (transposeB) k else n
        Arena.ofConfined().use { arena ->
            val na = arena.stageMatrixSegment(a, aOffset, aRows, aCols, lda)
            val nb = arena.stageMatrixSegment(b, bOffset, bRows, bCols, ldb)
            val nc = arena.stageMatrix(c, cOffset, m, n, ldc, lower = lower, read = beta != 0.0)
            if (lower == null) {
                handle(EngineImplementation.Gemm).invokeExact(
                    Cblas.COL_MAJOR, transposeFor(transposeA), transposeFor(transposeB), m, n, k, alpha,
                    na, maxOf(1, aRows), nb, maxOf(1, bRows), beta,
                    nc.segment, nc.leadingDimension,
                )
            } else {
                handle(EngineImplementation.Gemmt).invokeExact(
                    Cblas.COL_MAJOR, uploFor(lower), transposeFor(transposeA), transposeFor(transposeB), n, k, alpha,
                    na, maxOf(1, aRows), nb, maxOf(1, bRows), beta,
                    nc.segment, nc.leadingDimension,
                )
            }
            nc.writeBack()
        }
    }

    override fun cblasSymm(
        alpha: Double,
        a: DoubleArray,
        aOffset: Int,
        lda: Int,
        lower: Boolean,
        b: DoubleArray,
        bOffset: Int,
        ldb: Int,
        beta: Double,
        c: DoubleArray,
        cOffset: Int,
        m: Int,
        n: Int,
        ldc: Int,
        rightSide: Boolean,
    ) {
        val order = if (rightSide) n else m
        Arena.ofConfined().use { arena ->
            val na = arena.stageMatrixSegment(a, aOffset, order, order, lda, lower = lower)
            val nb = arena.stageMatrixSegment(b, bOffset, m, n, ldb)
            val nc = arena.stageMatrix(c, cOffset, m, n, ldc, read = beta != 0.0)
            handle(EngineImplementation.Symm).invokeExact(
                Cblas.COL_MAJOR, sideFor(rightSide), uploFor(lower), m, n, alpha,
                na, maxOf(1, order), nb, maxOf(1, m), beta,
                nc.segment, nc.leadingDimension,
            )
            nc.writeBack()
        }
    }

    override fun cblasSyrk(
        alpha: Double,
        a: DoubleArray,
        aOffset: Int,
        lda: Int,
        transposeA: Boolean,
        beta: Double,
        c: DoubleArray,
        cOffset: Int,
        n: Int,
        k: Int,
        ldc: Int,
        lower: Boolean,
    ) {
        val aRows = if (transposeA) k else n
        val aCols = if (transposeA) n else k
        Arena.ofConfined().use { arena ->
            val na = arena.stageMatrixSegment(a, aOffset, aRows, aCols, lda)
            val nc = arena.stageMatrix(c, cOffset, n, n, ldc, lower = lower, read = beta != 0.0)
            handle(EngineImplementation.Syrk).invokeExact(
                Cblas.COL_MAJOR, uploFor(lower), transposeFor(transposeA),
                n, k, alpha, na, maxOf(1, aRows), beta,
                nc.segment, nc.leadingDimension,
            )
            nc.writeBack()
        }
    }

    override fun cblasSyr2k(
        alpha: Double,
        a: DoubleArray,
        aOffset: Int,
        lda: Int,
        b: DoubleArray,
        bOffset: Int,
        ldb: Int,
        transposeA: Boolean,
        beta: Double,
        c: DoubleArray,
        cOffset: Int,
        n: Int,
        k: Int,
        ldc: Int,
        lower: Boolean,
    ) {
        val aRows = if (transposeA) k else n
        val aCols = if (transposeA) n else k
        Arena.ofConfined().use { arena ->
            val na = arena.stageMatrixSegment(a, aOffset, aRows, aCols, lda)
            val nb = arena.stageMatrixSegment(b, bOffset, aRows, aCols, ldb)
            val nc = arena.stageMatrix(c, cOffset, n, n, ldc, lower = lower, read = beta != 0.0)
            handle(EngineImplementation.Syr2k).invokeExact(
                Cblas.COL_MAJOR, uploFor(lower), transposeFor(transposeA),
                n, k, alpha, na, maxOf(1, aRows),
                nb, maxOf(1, aRows), beta, nc.segment, nc.leadingDimension,
            )
            nc.writeBack()
        }
    }

    override fun cblasTriangularMatrix(
        operation: EngineImplementation,
        alpha: Double,
        a: DoubleArray,
        aOffset: Int,
        lda: Int,
        lower: Boolean,
        unitDiag: Boolean,
        transposeA: Boolean,
        b: DoubleArray,
        bOffset: Int,
        m: Int,
        n: Int,
        ldb: Int,
        rightSide: Boolean,
    ) {
        val order = if (rightSide) n else m
        Arena.ofConfined().use { arena ->
            val na = arena.stageMatrixSegment(a, aOffset, order, order, lda, lower = lower, unitDiag = unitDiag)
            val nb = arena.stageMatrix(b, bOffset, m, n, ldb)
            handle(operation).invokeExact(
                Cblas.COL_MAJOR, sideFor(rightSide), uploFor(lower),
                transposeFor(transposeA), diagFor(unitDiag), m, n, alpha,
                na, maxOf(1, order), nb.segment, nb.leadingDimension,
            )
            nb.writeBack()
        }
    }
}
