package com.eignex.koblas.bench

import com.eignex.koblas.KoblasEngine
import com.eignex.koblas.Vendor
import com.eignex.koblas.internal.engine.EngineImplementation
import com.eignex.koblas.internal.host.HostBlas
import com.eignex.koblas.internal.host.ThreadEvidence
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * The vendor arm has to run the same workload as the arms it will be compared against, and has to say what it
 * ran. Both are checked here: the sentinel a case returns is a function of its output, so agreement with the
 * scalar arm on the same case means the two arms computed the same thing from the same fixtures.
 */
class VendorArmTest {
    private fun vendor(): KoblasEngine? = Vendor.entries.firstNotNullOfOrNull { KoblasEngine.exactVendor(it) }

    private val dense = listOf(
        "dot+512+uniform",
        "copy+17+uniform",
        "copy+17+uniform+stride=-2",
        "dot+17+uniform+stride=2",
        "nrm2+17+uniform+stride=-1",
        "rot+17+uniform+stride=-2",
        "gemm+7x5x11+uniform+layout=borrowed",
        "axpy+512+uniform",
        "scal+512+uniform",
        "nrm2+512+uniform",
        "asum+512+uniform",
        "iamax+512+uniform",
        "swap+512+uniform",
        "rot+512+uniform",
        "gemv+64x48+uniform",
        "gemv+64x48+uniform+transA=T",
        "symv+48+uniform+uplo=L",
        "symv+48+uniform+uplo=U",
        "ger+64x48+uniform",
        "syr+48+uniform+uplo=L",
        "syr2+48+uniform+uplo=U",
        "trsv+48+triangular+uplo=L+transA=N+diag=N",
        "trsv+48+triangular+uplo=U+transA=T+diag=N",
        "trsv+48+triangular+uplo=L+transA=N+diag=U",
        "trmv+48+triangular+uplo=U+transA=T+diag=U",
        "gemm+32x21x48+uniform",
        "gemm+32x21x48+uniform+transA=T",
        "gemm+32x21x48+uniform+transB=T",
        "symm+32x21+uniform+side=L+uplo=L",
        "symm+32x21+uniform+side=R+uplo=U",
        "gemmt+32x21+uniform+uplo=L+transA=N+transB=N",
        "gemmt+32x21+uniform+uplo=U+transA=T+transB=T",
        "syrk+32x21+uniform+uplo=L+transA=N",
        "syrk+32x21+uniform+uplo=U+transA=T",
        "syr2k+32x21+uniform+uplo=U+transA=T",
        "trsm+32x16+triangular+side=L+uplo=L+transA=N+diag=N",
        "trmm+32x16+triangular+side=R+uplo=U+transA=T+diag=N",
    )

    @Test
    fun `every dense vendor case agrees with the scalar arm on the same fixtures`() {
        val blas = vendor()
        if (blas == null) {
            println("SKIPPED: no CBLAS library installed; the vendor arm was not verified on this host")
            return
        }
        for (line in dense) {
            val case = Cases.parseSingle(line)
            val admission = assertIs<ArmAdmission.Accepted>(admitArm(case, blas, vendor = true), case.id)
            val work = denseWork(case, blas)
            val reference = denseWork(case, KoblasEngine.scalar)

            val actual = work.run()
            val expected = reference.run()

            assertEquals(reference.timingMode, admission.timingMode, "${case.id} changed its timing boundary")
            assertEquals(reference.timingMode, work.timingMode, "${case.id} changed its timing boundary")
            assertTrue(
                abs(actual - expected) <= 1e-9 * maxOf(1.0, abs(expected)),
                "${case.id} produced $actual against the scalar arm's $expected",
            )
        }
    }

    @Test
    fun `a timed vendor case reports the implementation it called`() {
        val blas = vendor()
        if (blas == null) {
            println("SKIPPED: no CBLAS library installed; vendor attribution was not verified on this host")
            return
        }
        val case = Cases.parseSingle("gemm+32x21x48+uniform")

        val admission = assertIs<ArmAdmission.Accepted>(admitArm(case, blas, vendor = true))

        assertEquals(blas.name, admission.provider)
        assertEquals(
            "${blas.vendor!!.vendorName}/Gemm",
            admission.kernel,
            "a vendor arm must identify the implementation it calls",
        )
    }

    @Test
    fun `declared vendor exports qualify and missing exports are declined before timing`() {
        val gemmCase = Cases.parseSingle("gemm+4x4x4+uniform")
        val gemmtCase = Cases.parseSingle("gemmt+4x4+uniform+uplo=L+transA=N+transB=N")
        val blas = KoblasEngine(
            "openblas",
            roles = null,
            host = fakeHost(Vendor.OpenBlas, setOf(EngineImplementation.Gemm)),
        )

        assertIs<ArmAdmission.Accepted>(admitArm(gemmCase, blas, vendor = true))
        val declined = assertIs<ArmAdmission.Declined>(admitArm(gemmtCase, blas, vendor = true))
        assertTrue("does not supply Gemmt" in declined.reason, declined.reason)
    }

    @Test
    fun `vendor modes name a vendor and other modes do not`() {
        assertEquals(Vendor.OneMkl, BenchMode.parse("jvm-vendor-onemkl").vendor)
        assertEquals(Vendor.OneMkl, BenchMode.parse("native-vendor-onemkl").vendor)
        assertEquals(Vendor.OpenBlas, BenchMode.parse("jvm-vendor-openblas").vendor)
        assertNull(BenchMode.parse("jvm-simd").vendor)
        assertNull(BenchMode.parse("native").vendor)
        assertNull(BenchMode.parse("jvm-owned").vendor)
    }
}

internal fun fakeHost(
    vendor: Vendor,
    operations: Set<EngineImplementation>,
    libraryPath: String = "",
    version: String = "",
    threadEvidence: ThreadEvidence = ThreadEvidence.Unconfirmed,
): HostBlas = object : HostBlas {
    override val vendor = vendor
    override val implementations = operations
    override val libraryPath = libraryPath
    override val version = version
    override val threadEvidence = threadEvidence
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
    ) = error("unused")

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
    ) = error("unused")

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
    ) = error("unused")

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
    ) = error("unused")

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
    ) = error("unused")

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
    ) = error("unused")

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
    ) = error("unused")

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
    ) = error("unused")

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
    ) = error("unused")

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
    ) = error("unused")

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
    ) = error("unused")
}
