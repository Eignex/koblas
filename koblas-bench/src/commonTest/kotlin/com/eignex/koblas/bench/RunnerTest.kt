package com.eignex.koblas.bench

import com.eignex.koblas.KoblasEngine
import com.eignex.koblas.Vendor
import com.eignex.koblas.internal.engine.EngineImplementation
import com.eignex.koblas.internal.engine.EngineImplementation.Copy
import com.eignex.koblas.internal.engine.EngineImplementation.Gemm
import com.eignex.koblas.internal.engine.EngineImplementation.Gemv
import com.eignex.koblas.internal.engine.EngineImplementation.GemvTransposed
import com.eignex.koblas.internal.engine.EngineImplementation.Scale
import com.eignex.koblas.internal.engine.EngineImplementation.Syrk
import com.eignex.koblas.internal.engine.EngineImplementation.Trsm
import com.eignex.koblas.internal.host.ThreadEvidence
import com.eignex.koblas.internal.kernels.KernelSet
import com.eignex.koblas.internal.kernels.VectorKernels
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs

class RunnerTest {
    @Test
    fun `recorded providers follow the actual threshold and layout dispatcher`() {
        var calls = 0
        val leaf = object : VectorKernels {
            override val name = "chosen"
            override fun minimumLength(implementation: EngineImplementation): Int = 64
            override fun requiresUnitStride(implementation: EngineImplementation): Boolean = true
            override val implementations = setOf(EngineImplementation.Dot)
            override fun dot(
                a: DoubleArray,
                aOff: Int,
                b: DoubleArray,
                bOff: Int,
                len: Int,
                aStride: Int,
                bStride: Int,
            ): Double {
                calls++
                return KoblasEngine.scalar.vectors.dot(a, aOff, b, bOff, len, aStride, bStride)
            }
        }
        val engine = KoblasEngine("threshold", KernelSet(vectors = leaf))
        val cases = listOf(
            "dot+63+uniform" to "portable",
            "dot+64+uniform" to leaf.id,
            "dot+64+uniform+stride=01" to leaf.id,
            "dot+64+uniform+stride=2" to "portable",
        )
        for ((id, expected) in cases) {
            calls = 0
            val case = Cases.parseSingle(id)
            val admission = assertIs<ArmAdmission.Accepted>(admitArm(case, engine, vendor = false))
            denseWork(case, engine).run()
            assertEquals(expected, admission.provider)
            assertEquals(expected == leaf.id, calls > 0)
        }
    }

    @Test
    fun `runner rejects invalid timing controls`() {
        val args = arrayOf("--case=dot+64+uniform", "--mode=native")
        for (invalid in listOf("samples=0", "warmups=-1", "target-ms=60001", "forks=2", "samples=many")) {
            assertFailsWith<IllegalArgumentException>(invalid) { runnerSettings(args + "--$invalid") }
        }
    }

    @Test
    fun `routing dimensions follow the measured engine call`() {
        val cases = listOf(
            "copy+32+uniform+stride=-2" to RoutingKey(Copy, 32, 1, contiguous = false),
            "scal+32+uniform" to RoutingKey(Scale, 32, 1),
            "gemv+16x32+uniform" to RoutingKey(Gemv, 16, 32),
            "gemv+16x32+uniform+transA=T" to RoutingKey(GemvTransposed, 32, 16),
            "trsm+16x32+triangular+side=R+uplo=L+transA=N+diag=N" to RoutingKey(Trsm, 16, 32, depth = 32),
            "syrk+16x32+uniform+uplo=L+transA=T" to RoutingKey(Syrk, 16, 16, depth = 32),
            "gemm+16x32x64+uniform+layout=borrowed" to RoutingKey(Gemm, 16, 32, depth = 64, borrowed = true),
        )
        for ((id, key) in cases) {
            assertEquals(key, Cases.parseSingle(id).routingKey(), id)
        }
    }

    @Test
    fun `host identity includes vendor path version and thread evidence`() {
        val cases = listOf(
            ThreadEvidence.Confirmed to "1-thread-confirmed",
            ThreadEvidence.Unconfirmed to "1-thread-unconfirmed",
        )
        for ((evidence, label) in cases) {
            val source = fakeHost(
                Vendor.OneMkl,
                setOf(EngineImplementation.Dot),
                libraryPath = "/mkl",
                version = "mkl-version",
                threadEvidence = evidence,
            )
            val engine = KoblasEngine("selected", host = source)

            val identity = engineIdentity("native-auto", engine)

            assertEquals("native-auto/selected/oneMKL//mkl/mkl-version/threads=$label/", identity)
        }
    }
}
