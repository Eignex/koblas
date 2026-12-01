package com.eignex.koblas.bench

import com.eignex.koblas.KoblasEngine
import com.eignex.koblas.koblas
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals

class SparseColumnsTest {
    @Test
    fun `column and raw timings measure the same offset support on every engine`() {
        for (operation in listOf("spdot-column", "spaxpy-column", "spscatter-column")) {
            for (rows in listOf(64, 4096)) {
                val columnCase = Cases.parse("$operation+$rows+sparse-uniform+density=0.125").single()
                val rawCase = Cases.parse("$operation-raw+$rows+sparse-uniform+density=0.125").single()
                for (engine in listOfNotNull(KoblasEngine.scalar, KoblasEngine.simd, koblas).distinct()) {
                    val column = sparseWork(columnCase, engine)
                    val raw = sparseWork(rawCase, engine)

                    assertEquals(raw.run(), column.run())
                    raw.result?.let { assertContentEquals(it, column.result) }
                    assertEquals(raw.timingMode, column.timingMode)
                    assertEquals(ENGINE_COMPARISON, column.comparisonKind)
                    assertEquals("${engine.name}/$operation", column.kernel)
                    assertEquals("${engine.name}/$operation-raw", raw.kernel)
                }
            }
        }
    }
}
