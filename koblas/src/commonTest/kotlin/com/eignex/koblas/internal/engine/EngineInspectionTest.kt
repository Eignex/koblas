package com.eignex.koblas.internal.engine

import com.eignex.koblas.*
import com.eignex.koblas.dense.RecordingBlas
import com.eignex.koblas.internal.engine.EngineImplementation.*
import kotlin.test.*

class EngineInspectionTest {
    @Test
    fun `an exact host only gets credit for exported vector operations`() {
        val host = RecordingBlas(implementations = setOf(Dot))
        val exact = exactHostEngine(host)

        assertFailsWith<UnsupportedOperationException> { exact.asum(1, doubleArrayOf(1.0)) }

        assertNull(exact.implementationFor(Asum, 1))
        assertEquals("unsupported", exact.providerFor(Asum, 1, 1, 1, true, false))
        assertEquals(host.id, exact.providerFor(Dot, 1, 1, 1, true, false))
    }

    @Test
    fun `host attribution follows execution across the cutoff and borrowed layouts`() {
        for (order in listOf(7, 8)) {
            for (borrowed in listOf(false, true)) {
                val host = RecordingBlas()
                val tuning = EngineTuning(
                    EngineRuntime.Native,
                    HostPlatform(OperatingSystem.Linux, Architecture.X86_64),
                    host.vendor,
                )
                val engine = KoblasEngine("test", host = host, tuning = tuning)
                val a = if (borrowed) {
                    DenseMatrix.zero(order + 2, order + 2).view(1, 1, order, order)
                } else {
                    DenseMatrix.zero(order, order)
                }
                val b = DenseMatrix.zero(order, order)
                val c = DenseMatrix.zero(order, order)
                val expected = host.takeIf { order == 8 && !borrowed }

                engine.gemm(1.0, a, false, b, false, 0.0, c)

                assertSame(expected, engine.wholeCallFor(Gemm, order, order, order, borrowed))
                assertEquals(expected?.id ?: "portable", engine.providerFor(Gemm, order, order, order, true, borrowed))
                assertEquals(if (expected == null) 0 else 1, host.calls.size)
            }
        }
    }

    @Test
    fun `exact engines are attributed to their host`() {
        val host = RecordingBlas()
        val exact = exactHostEngine(host)
        val a = DenseMatrix.zero(3, 3)

        exact.gemm(1.0, a, false, a, false, 0.0, DenseMatrix.zero(3, 3))

        assertSame(host, exact.wholeCallFor(Gemm, 3, 3, 3))
        assertEquals(host.id, exact.providerFor(Gemm, 3, 3, 3, true, false))
        assertEquals(1, host.calls.size)
        assertNull(KoblasEngine.scalar.wholeCallFor(Gemm, 3, 3, 3))
        assertEquals("portable", KoblasEngine.scalar.providerFor(Gemm, 3, 3, 3, true, false))
    }

    @Test
    fun `missing exact exports fail before a zero multiplier can overwrite the destination`() {
        val host = RecordingBlas(implementations = setOf(Dot))
        val exact = exactHostEngine(host)
        val a = DenseMatrix.zero(2, 2)
        val c = DenseMatrix.wrap(2, 2, doubleArrayOf(1.0, -0.0, 3.0, 4.0))
        val before = c.values.copyOf()

        assertFailsWith<UnsupportedOperationException> {
            exact.gemm(0.0, a, false, a, false, 0.0, c)
        }

        assertContentEquals(before, c.values)
        assertTrue(host.calls.isEmpty())
        assertNull(exact.wholeCallFor(Gemm, 2, 2, 2))
        assertEquals("unsupported", exact.providerFor(Gemm, 2, 2, 2, true, false))
    }

    @Test
    fun `missing exports report the schedule that executes the call`() {
        val host = RecordingBlas(implementations = setOf(Dot))
        val engine = KoblasEngine("test", host = host)
        val a = DenseMatrix.zero(3, 3)

        engine.gemm(1.0, a, false, a, false, 0.0, DenseMatrix.zero(3, 3))

        assertNull(engine.wholeCallFor(Gemm, 3, 3, 3))
        assertEquals("portable", engine.providerFor(Gemm, 3, 3, 3, true, false))
        assertTrue(host.calls.isEmpty())
    }
}
