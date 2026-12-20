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
 * Each handle is bound on the first call of its operation. Each call opens a confined arena, copies its
 * operands in, makes one non-critical downcall, copies its outputs back, and closes the arena on the way out
 * including on an exception. No operand is cached between calls and no segment escapes one, so instances are
 * safe to share and concurrent calls on one instance do not interfere.
 */
internal class JvmVendorBlas(private val library: JvmVendorLibrary) : HostBlas {
    override fun minimumLength(implementation: EngineImplementation): Int = 1

    override val vendor: Vendor get() = library.vendor
    override val libraryPath: String get() = library.resolvedFile
    override val version: String get() = library.version
    override val threadEvidence: ThreadEvidence get() = library.threadEvidence

    override val implementations: Set<EngineImplementation> =
        EngineImplementation.entries.filterTo(LinkedHashSet()) {
            descriptorFor(it) != null && library.exports(it.entryPoint)
        }

    private val handles: Array<MethodHandle?> = arrayOfNulls(EngineImplementation.entries.size)

    private fun handle(operation: EngineImplementation): MethodHandle {
        val exported = handles[operation.ordinal] ?: bind(operation)
        library.holdCallingThread()
        return exported
    }

    private fun bind(operation: EngineImplementation): MethodHandle {
        val descriptor = descriptorFor(operation)?.takeIf { operation in implementations }
            ?: throw UnsupportedOperationException("${operation.entryPoint} is not exported by ${vendor.vendorName}")
        return checkNotNull(library.handleOrNull(operation.entryPoint, descriptor)).also {
            handles[operation.ordinal] = it
        }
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
            val nx = arena.stageVector(a, aOff, len, aStride)
            val ny = arena.stageVector(b, bOff, len, bStride)
            handle(EngineImplementation.Dot)
                .invokeExact(len, nx.segment, nx.increment, ny.segment, ny.increment) as Double
        }
    }

    override fun nrm2(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Double =
        reduce(EngineImplementation.Nrm2, v, vOff, len, vStride)

    override fun asum(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Double =
        reduce(EngineImplementation.Asum, v, vOff, len, vStride)

    private fun reduce(operation: EngineImplementation, v: DoubleArray, vOff: Int, len: Int, vStride: Int): Double {
        if (len == 0) return 0.0
        return Arena.ofConfined().use { arena ->
            val nx = arena.stageVector(v, vOff, len, vStride)
            handle(operation).invokeExact(len, nx.segment, positiveIncrement(nx.increment, len)) as Double
        }
    }

    override fun iamax(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Int {
        if (len == 0) return -1
        return Arena.ofConfined().use { arena ->
            val nx = arena.stageVector(v, vOff, len, vStride)
            val found = handle(EngineImplementation.Iamax)
                .invokeExact(len, nx.segment, positiveIncrement(nx.increment, len)) as Int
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
            val nx = arena.stageVector(x, xOff, len, xStride)
            val ny = arena.stageVector(y, yOff, len, yStride)
            handle(EngineImplementation.Axpy)
                .invokeExact(len, alpha, nx.segment, nx.increment, ny.segment, ny.increment)
            ny.writeBack()
        }
    }

    override fun scale(v: DoubleArray, vOff: Int, alpha: Double, len: Int, vStride: Int) {
        if (len == 0) return
        Arena.ofConfined().use { arena ->
            val nx = arena.stageVector(v, vOff, len, vStride)
            handle(EngineImplementation.Scale)
                .invokeExact(len, alpha, nx.segment, positiveIncrement(nx.increment, len))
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
            val nx = arena.stageVector(a, aOff, len, aStride)
            val ny = arena.stageVector(b, bOff, len, bStride)
            handle(operation).invokeExact(len, nx.segment, nx.increment, ny.segment, ny.increment)
            if (exchange) nx.writeBack()
            ny.writeBack()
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
            val na = arena.stageMatrix(a, aOffset, rows, columns, lda)
            val nx = arena.stageVector(x, xOffset, xSize, xStride)
            val ny = arena.stageVector(y, yOffset, ySize, yStride, read = beta != 0.0)
            handle(EngineImplementation.Gemv).invokeExact(
                Cblas.COL_MAJOR, transposeFor(transpose), rows, columns, alpha,
                na.segment, na.leadingDimension, nx.segment, nx.increment, beta, ny.segment, ny.increment,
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
            val na = arena.stageMatrix(a, aOffset, order, order, lda, lower = lower)
            val nx = arena.stageVector(x, xOffset, order, xStride)
            val ny = arena.stageVector(y, yOffset, order, yStride, read = beta != 0.0)
            handle(EngineImplementation.Symv).invokeExact(
                Cblas.COL_MAJOR, uploFor(lower), order, alpha,
                na.segment, na.leadingDimension, nx.segment, nx.increment, beta, ny.segment, ny.increment,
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
            val nx = arena.stageVector(x, xOffset, rows, xStride)
            val ny = arena.stageVector(y, yOffset, columns, yStride)
            handle(EngineImplementation.Ger).invokeExact(
                Cblas.COL_MAJOR, rows, columns, alpha,
                nx.segment, nx.increment, ny.segment, ny.increment, na.segment, na.leadingDimension,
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
            val nx = arena.stageVector(x, xOffset, order, xStride)
            handle(EngineImplementation.Syr).invokeExact(
                Cblas.COL_MAJOR, uploFor(lower), order, alpha,
                nx.segment, nx.increment, na.segment, na.leadingDimension,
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
            val nx = arena.stageVector(x, xOffset, order, xStride)
            val ny = arena.stageVector(y, yOffset, order, yStride)
            handle(EngineImplementation.Syr2).invokeExact(
                Cblas.COL_MAJOR, uploFor(lower), order, alpha,
                nx.segment, nx.increment, ny.segment, ny.increment, na.segment, na.leadingDimension,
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
            val na = arena.stageMatrix(a, aOffset, order, order, lda, lower = lower, unitDiag = unitDiag)
            val nx = arena.stageVector(x, xOffset, order, xStride)
            handle(operation).invokeExact(
                Cblas.COL_MAJOR, uploFor(lower), transposeFor(transpose), diagFor(unitDiag),
                order, na.segment, na.leadingDimension, nx.segment, nx.increment,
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
    ) {
        val aRows = if (transposeA) k else m
        val aCols = if (transposeA) m else k
        val bRows = if (transposeB) n else k
        val bCols = if (transposeB) k else n
        Arena.ofConfined().use { arena ->
            val na = arena.stageMatrix(a, aOffset, aRows, aCols, lda)
            val nb = arena.stageMatrix(b, bOffset, bRows, bCols, ldb)
            val nc = arena.stageMatrix(c, cOffset, m, n, ldc, read = beta != 0.0)
            handle(EngineImplementation.Gemm).invokeExact(
                Cblas.COL_MAJOR, transposeFor(transposeA), transposeFor(transposeB),
                m, n, k, alpha,
                na.segment, na.leadingDimension, nb.segment, nb.leadingDimension, beta,
                nc.segment, nc.leadingDimension,
            )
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
            val na = arena.stageMatrix(a, aOffset, order, order, lda, lower = lower)
            val nb = arena.stageMatrix(b, bOffset, m, n, ldb)
            val nc = arena.stageMatrix(c, cOffset, m, n, ldc, read = beta != 0.0)
            handle(EngineImplementation.Symm).invokeExact(
                Cblas.COL_MAJOR, sideFor(rightSide), uploFor(lower), m, n, alpha,
                na.segment, na.leadingDimension, nb.segment, nb.leadingDimension, beta,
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
            val na = arena.stageMatrix(a, aOffset, aRows, aCols, lda)
            val nc = arena.stageMatrix(c, cOffset, n, n, ldc, lower = lower, read = beta != 0.0)
            handle(EngineImplementation.Syrk).invokeExact(
                Cblas.COL_MAJOR, uploFor(lower), transposeFor(transposeA),
                n, k, alpha, na.segment, na.leadingDimension, beta,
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
            val na = arena.stageMatrix(a, aOffset, aRows, aCols, lda)
            val nb = arena.stageMatrix(b, bOffset, aRows, aCols, ldb)
            val nc = arena.stageMatrix(c, cOffset, n, n, ldc, lower = lower, read = beta != 0.0)
            handle(EngineImplementation.Syr2k).invokeExact(
                Cblas.COL_MAJOR, uploFor(lower), transposeFor(transposeA),
                n, k, alpha, na.segment, na.leadingDimension,
                nb.segment, nb.leadingDimension, beta, nc.segment, nc.leadingDimension,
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
            val na = arena.stageMatrix(a, aOffset, order, order, lda, lower = lower, unitDiag = unitDiag)
            val nb = arena.stageMatrix(b, bOffset, m, n, ldb)
            handle(operation).invokeExact(
                Cblas.COL_MAJOR, sideFor(rightSide), uploFor(lower),
                transposeFor(transposeA), diagFor(unitDiag), m, n, alpha,
                na.segment, na.leadingDimension, nb.segment, nb.leadingDimension,
            )
            nb.writeBack()
        }
    }

    /** Calls only this library's exported `cblas_dgemmt`. */
    override fun cblasGemmt(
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
        n: Int,
        k: Int,
        ldc: Int,
        lower: Boolean,
    ) {
        val aRows = if (transposeA) k else n
        val aCols = if (transposeA) n else k
        val bRows = if (transposeB) n else k
        val bCols = if (transposeB) k else n
        Arena.ofConfined().use { arena ->
            val na = arena.stageMatrix(a, aOffset, aRows, aCols, lda)
            val nb = arena.stageMatrix(b, bOffset, bRows, bCols, ldb)
            val nc = arena.stageMatrix(c, cOffset, n, n, ldc, lower = lower, read = beta != 0.0)
            handle(EngineImplementation.Gemmt).invokeExact(
                Cblas.COL_MAJOR, uploFor(lower), transposeFor(transposeA),
                transposeFor(transposeB), n, k, alpha,
                na.segment, na.leadingDimension, nb.segment, nb.leadingDimension, beta,
                nc.segment, nc.leadingDimension,
            )
            nc.writeBack()
        }
    }
}
