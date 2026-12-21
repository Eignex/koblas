package com.eignex.koblas.bench

import com.eignex.koblas.KoblasEngine
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs

class JvmRunnerTest {
    @Test
    fun `matrix workloads identify the selected kernel set`() {
        for (case in listOf("gemv+128x128+uniform", "gemm+64x64x64+uniform")) {
            assertEquals("portable", JvmBenchmarkBridge.create("jvm-scalar", case).provider)
            if (KoblasEngine.simd != null) {
                assertEquals("jvm-simd", JvmBenchmarkBridge.create("jvm-simd", case).provider)
            }
        }
    }

    @Test
    fun `measured forks preserve admission for engine workloads`() {
        val cases = Cases.parse(
            """
            gemm+15x7x31+uniform
            dot+7+uniform
            """.trimIndent(),
        )
        val exact = if (KoblasEngine.simd != null) "jvm-simd" else "jvm-scalar"
        val engines = buildMap {
            if (KoblasEngine.simd != null) put("jvm-owned", KoblasEngine.select("owned"))
            put(exact, KoblasEngine.simd ?: KoblasEngine.scalar)
        }
        for ((mode, engine) in engines) {
            for (case in cases) {
                val expected = assertIs<ArmAdmission.Accepted>(admitArm(case, engine, vendor = false))
                val expectedWork = denseWork(case, engine)
                val actual = JvmBenchmarkBridge.create(mode, case.id)
                assertEquals(expected.provider, actual.provider, case.id)
                assertEquals(expected.kernel, actual.kernel, case.id)
                assertEquals(expectedWork.run(), actual.run(), case.id)
            }
        }
    }
}
