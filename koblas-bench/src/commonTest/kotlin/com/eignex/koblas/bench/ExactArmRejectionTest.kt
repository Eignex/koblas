package com.eignex.koblas.bench

import com.eignex.koblas.KoblasEngine
import com.eignex.koblas.Vendor
import com.eignex.koblas.internal.engine.EngineImplementation
import com.eignex.koblas.internal.host.HostBlas
import kotlin.test.*

class ExactArmRejectionTest {
    private fun backend(operations: Set<EngineImplementation>): KoblasEngine =
        KoblasEngine("openblas", roles = null, host = fakeHost(Vendor.OpenBlas, operations))

    @Test
    fun `declared vendor exports qualify for exact timing`() {
        val binding = backend(setOf(EngineImplementation.Gemm))
        assertNull(exactArmRejection(binding, EngineImplementation.Gemm))
    }

    @Test
    fun `missing exports are rejected before timing`() {
        val binding = backend(emptySet())
        assertNotNull(exactArmRejection(binding, EngineImplementation.Gemmt))
    }
}

internal fun fakeHost(
    vendor: Vendor,
    operations: Set<EngineImplementation>,
    libraryPath: String = "",
    version: String = "",
    threadEvidence: com.eignex.koblas.internal.host.ThreadEvidence =
        com.eignex.koblas.internal.host.ThreadEvidence.Unconfirmed,
): HostBlas = object : HostBlas {
    override val vendor = vendor
    override val implementations = operations
    override val libraryPath = libraryPath
    override val version = version
    override val threadEvidence = threadEvidence
    override fun cblasGemv(
        alpha: Double, a: DoubleArray, aOffset: Int, rows: Int, columns: Int, lda: Int, transpose: Boolean,
        x: DoubleArray, xOffset: Int, xStride: Int, beta: Double, y: DoubleArray, yOffset: Int, yStride: Int,
    ) = error("unused")
    override fun cblasSymv(
        alpha: Double, a: DoubleArray, aOffset: Int, order: Int, lda: Int, lower: Boolean,
        x: DoubleArray, xOffset: Int, xStride: Int, beta: Double, y: DoubleArray, yOffset: Int, yStride: Int,
    ) = error("unused")
    override fun cblasGer(
        alpha: Double, x: DoubleArray, xOffset: Int, xStride: Int, y: DoubleArray, yOffset: Int, yStride: Int,
        a: DoubleArray, aOffset: Int, rows: Int, columns: Int, lda: Int,
    ) = error("unused")
    override fun cblasSyr(
        alpha: Double, x: DoubleArray, xOffset: Int, xStride: Int,
        a: DoubleArray, aOffset: Int, order: Int, lda: Int, lower: Boolean,
    ) = error("unused")
    override fun cblasSyr2(
        alpha: Double, x: DoubleArray, xOffset: Int, xStride: Int, y: DoubleArray, yOffset: Int, yStride: Int,
        a: DoubleArray, aOffset: Int, order: Int, lda: Int, lower: Boolean,
    ) = error("unused")
    override fun cblasTriangularVector(
        operation: EngineImplementation, a: DoubleArray, aOffset: Int, order: Int, lda: Int,
        lower: Boolean, unitDiag: Boolean, transpose: Boolean, x: DoubleArray, xOffset: Int, xStride: Int,
    ) = error("unused")
    override fun cblasGemm(
        alpha: Double, a: DoubleArray, aOffset: Int, lda: Int, transposeA: Boolean,
        b: DoubleArray, bOffset: Int, ldb: Int, transposeB: Boolean, beta: Double,
        c: DoubleArray, cOffset: Int, m: Int, n: Int, k: Int, ldc: Int,
    ) = error("unused")
    override fun cblasGemmt(
        alpha: Double, a: DoubleArray, aOffset: Int, lda: Int, transposeA: Boolean,
        b: DoubleArray, bOffset: Int, ldb: Int, transposeB: Boolean, beta: Double,
        c: DoubleArray, cOffset: Int, n: Int, k: Int, ldc: Int, lower: Boolean,
    ) = error("unused")
    override fun cblasSymm(
        alpha: Double, a: DoubleArray, aOffset: Int, lda: Int, lower: Boolean,
        b: DoubleArray, bOffset: Int, ldb: Int, beta: Double,
        c: DoubleArray, cOffset: Int, m: Int, n: Int, ldc: Int, rightSide: Boolean,
    ) = error("unused")
    override fun cblasSyrk(
        alpha: Double, a: DoubleArray, aOffset: Int, lda: Int, transposeA: Boolean, beta: Double,
        c: DoubleArray, cOffset: Int, n: Int, k: Int, ldc: Int, lower: Boolean,
    ) = error("unused")
    override fun cblasSyr2k(
        alpha: Double, a: DoubleArray, aOffset: Int, lda: Int, b: DoubleArray, bOffset: Int, ldb: Int,
        transposeA: Boolean, beta: Double, c: DoubleArray, cOffset: Int, n: Int, k: Int, ldc: Int, lower: Boolean,
    ) = error("unused")
    override fun cblasTriangularMatrix(
        operation: EngineImplementation, alpha: Double, a: DoubleArray, aOffset: Int, lda: Int,
        lower: Boolean, unitDiag: Boolean, transposeA: Boolean,
        b: DoubleArray, bOffset: Int, m: Int, n: Int, ldb: Int, rightSide: Boolean,
    ) = error("unused")
}
