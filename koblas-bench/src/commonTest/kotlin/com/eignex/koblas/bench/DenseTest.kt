package com.eignex.koblas.bench

import com.eignex.koblas.KoblasEngine
import com.eignex.koblas.koblas
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertTrue

class DenseTest {
    @Test
    fun `strided vector fixtures reject spans that overflow an array length`() {
        for (stride in listOf(1_073_741_824, -1_073_741_824)) {
            val case = Cases.parseSingle("dot+5+uniform+stride=$stride")

            assertFailsWith<IllegalArgumentException> { denseWork(case, KoblasEngine.scalar) }
        }
    }

    @Test
    fun `norm cases agree across engines and name the selected engine`() {
        val case = Cases.parseSingle("nrm2+512+uniform")
        val expected = denseWork(case, KoblasEngine.scalar).run()
        for (engine in listOfNotNull(KoblasEngine.scalar, KoblasEngine.simd)) {
            val admission = assertIs<ArmAdmission.Accepted>(admitArm(case, engine, vendor = false))
            val work = denseWork(case, engine)

            assertEquals("${engine.name}/nrm2", admission.kernel)
            assertEquals(expected, work.run(), 1e-12)
        }
    }

    @Test
    fun `every product case runs on every engine and names it`() {
        val cases = REPRESENTATIVE_PRODUCT_CASES.map(Cases::parseSingle)
        val expectedOperations = operationSpecs.filterValues { it.implementation.level == 3 }.keys
        assertEquals(expectedOperations, cases.map { it.operation }.toSet())
        val engines = listOfNotNull<KoblasEngine>(KoblasEngine.scalar, KoblasEngine.simd)
        for (case in cases) {
            for (engine in engines) {
                val admission = assertIs<ArmAdmission.Accepted>(admitArm(case, engine, vendor = false))
                val work = denseWork(case, engine)
                assertEquals("${engine.name}/${case.operation}", admission.kernel)
                assertTrue(work.run().isFinite(), "${case.id} on ${engine.name} produced no finite sink")
            }
        }
    }

    @Test
    fun `borrowed product cases verify padding on every requested engine`() {
        for (transpose in listOf("", "+transA=T", "+transB=T")) {
            val case = Cases.parseSingle("gemm+17x9x31+uniform$transpose+layout=borrowed")
            for (engine in listOfNotNull(koblas, KoblasEngine.scalar, KoblasEngine.simd).distinct()) {
                val admission = assertIs<ArmAdmission.Accepted>(admitArm(case, engine, vendor = false))
                val work = denseWork(case, engine)
                assertTrue(work.run().isFinite())
                assertEquals("${engine.name}/gemm", admission.kernel)
            }
        }
    }

    @Test
    fun `strided vector workloads preserve padding and agree with the scalar reference`() {
        for (operation in listOf("dot", "copy", "axpy", "scal", "nrm2", "asum", "iamax", "swap", "rot")) {
            for (stride in listOf(2, -1, -2, 256, -257)) {
                val case = Cases.parseSingle("$operation+17+uniform+stride=$stride")
                for (engine in listOfNotNull(KoblasEngine.scalar, KoblasEngine.simd, koblas)) {
                    val admission = assertIs<ArmAdmission.Accepted>(admitArm(case, engine, vendor = false))
                    val work = denseWork(case, engine)
                    assertTrue(work.run().isFinite())
                    assertTrue(admission.provider.isNotEmpty())
                }
            }
        }
    }

    private companion object {
        /**
         * One case of each general, structured and triangular product, in both orientations. Deliberately
         * smaller than the shapes the workload carries, since each case's preflight costs the cube of the order.
         *
         * A square of forty-eight is packed into tiles on every backend here, and a triangle of ninety-six is
         * more than one diagonal block, so the blocked paths are what preflight checks.
         */
        val REPRESENTATIVE_PRODUCT_CASES = listOf(
            "gemm+64x64x128+uniform",
            "gemm+256x2x512+uniform+transA=T+transB=T",
            "gemmt+48x48+uniform+uplo=L+transA=N+transB=N",
            "gemmt+48x48+uniform+uplo=U+transA=T+transB=T",
            "syrk+48x48+uniform+uplo=L+transA=N",
            "syr2k+48x48+uniform+uplo=L+transA=N",
            "symm+48x48+uniform+side=L+uplo=L",
            "symm+48x48+uniform+side=R+uplo=U",
            "trsm+96x16+triangular+side=L+uplo=L+transA=N+diag=N",
            "trsm+96x1+triangular+side=L+uplo=L+transA=N+diag=N",
            "trsm+16x96+triangular+side=R+uplo=L+transA=N+diag=N",
            "trsm+96x16+triangular+side=L+uplo=U+transA=T+diag=U",
            "trmm+96x16+triangular+side=L+uplo=U+transA=T+diag=N",
        )
    }
}
