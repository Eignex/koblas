@file:Suppress("TooManyFunctions", "LongParameterList") // the CBLAS double-precision surface

package com.eignex.koblas.dense

import com.eignex.koblas.*
import com.eignex.koblas.internal.engine.EngineImplementation
import com.eignex.koblas.internal.host.HostBlas
import com.eignex.koblas.internal.host.ThreadEvidence

/** The routine that reached the host and the matrices it was handed, so tests can tell caller storage from copies. */
internal class BlasCall(val operation: EngineImplementation, val matrices: List<DenseMatrix> = emptyList()) {
    override fun toString(): String = buildString {
        append(operation.name.lowercase())
        for (m in matrices) append(" ").append(m.rows).append('x').append(m.cols)
    }
}

/**
 * Records [KoblasEngine] host calls without computing, so a test can tell which routines a composition sent
 * across and whether the matrices they received are the caller's storage or staged copies.
 */
internal open class RecordingBlas(
    override val implementations: Set<EngineImplementation> = EngineImplementation.entries.filter {
        it.entryPoint.isNotEmpty()
    }.toSet(),
    override val vendor: Vendor = Vendor.OpenBlas,
) : HostBlas {
    private val recorded = mutableListOf<BlasCall>()

    /** Every call received so far, in order. */
    val calls: List<BlasCall> get() = recorded

    /** The one call received, failing when the count is anything else. */
    fun single(): BlasCall = recorded.single()

    private fun record(operation: EngineImplementation, vararg matrices: DenseMatrix) {
        recorded += BlasCall(operation, matrices.toList())
    }

    override val libraryPath: String get() = "/recording"
    override val version: String get() = "recording"
    override val threadEvidence: ThreadEvidence get() = ThreadEvidence.Confirmed

    override fun dot(
        a: DoubleArray,
        aOff: Int,
        b: DoubleArray,
        bOff: Int,
        len: Int,
        aStride: Int,
        bStride: Int,
    ): Double {
        record(EngineImplementation.Dot)
        return 0.0
    }

    override fun nrm2(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Double {
        record(EngineImplementation.Nrm2)
        return 0.0
    }

    override fun asum(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Double {
        record(EngineImplementation.Asum)
        return 0.0
    }

    override fun iamax(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Int {
        record(EngineImplementation.Iamax)
        return 0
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
    ) = record(EngineImplementation.Axpy)

    override fun scale(v: DoubleArray, vOff: Int, alpha: Double, len: Int, vStride: Int) =
        record(EngineImplementation.Scale)

    override fun copy(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int, len: Int, aStride: Int, bStride: Int) =
        record(EngineImplementation.Copy)

    override fun swap(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int, len: Int, aStride: Int, bStride: Int) =
        record(EngineImplementation.Swap)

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
    ) = record(EngineImplementation.Rot)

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
    ) = record(EngineImplementation.Gemv, DenseMatrix.wrap(rows, columns, a, aOffset, lda))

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
    ) = record(EngineImplementation.Symv, DenseMatrix.wrap(order, order, a, aOffset, lda))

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
    ) = record(EngineImplementation.Ger, DenseMatrix.wrap(rows, columns, a, aOffset, lda))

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
    ) = record(EngineImplementation.Syr, DenseMatrix.wrap(order, order, a, aOffset, lda))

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
    ) = record(EngineImplementation.Syr2, DenseMatrix.wrap(order, order, a, aOffset, lda))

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
    ) = record(operation, DenseMatrix.wrap(order, order, a, aOffset, lda))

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
        record(
            EngineImplementation.Gemm,
            DenseMatrix.wrap(aRows, aCols, a, aOffset, lda),
            DenseMatrix.wrap(bRows, bCols, b, bOffset, ldb),
            DenseMatrix.wrap(m, n, c, cOffset, ldc),
        )
    }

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
        record(
            EngineImplementation.Gemmt,
            DenseMatrix.wrap(aRows, aCols, a, aOffset, lda),
            DenseMatrix.wrap(bRows, bCols, b, bOffset, ldb),
            DenseMatrix.wrap(n, n, c, cOffset, ldc),
        )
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
        record(
            EngineImplementation.Symm,
            DenseMatrix.wrap(order, order, a, aOffset, lda),
            DenseMatrix.wrap(m, n, b, bOffset, ldb),
            DenseMatrix.wrap(m, n, c, cOffset, ldc),
        )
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
        record(
            EngineImplementation.Syrk,
            DenseMatrix.wrap(aRows, aCols, a, aOffset, lda),
            DenseMatrix.wrap(n, n, c, cOffset, ldc),
        )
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
        record(
            EngineImplementation.Syr2k,
            DenseMatrix.wrap(aRows, aCols, a, aOffset, lda),
            DenseMatrix.wrap(aRows, aCols, b, bOffset, ldb),
            DenseMatrix.wrap(n, n, c, cOffset, ldc),
        )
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
        record(
            operation,
            DenseMatrix.wrap(order, order, a, aOffset, lda),
            DenseMatrix.wrap(m, n, b, bOffset, ldb),
        )
    }
}
