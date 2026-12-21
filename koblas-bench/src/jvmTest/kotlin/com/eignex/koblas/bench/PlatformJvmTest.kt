package com.eignex.koblas.bench

import com.eignex.koblas.KoblasEngine
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class PlatformJvmTest {
    @Test
    fun `jvm scalar mode resolves the exact built in engine`() {
        val engine = resolveEngine(BenchMode.parse("jvm-scalar"))

        assertEquals("jvm-scalar/scalar", engineIdentity("jvm-scalar", engine))
        assertTrue(engine === KoblasEngine.scalar)
    }

    @Test
    fun `jvm simd mode resolves the vector api engine or refuses to stand in for it`() {
        val available = KoblasEngine.simd
        val mode = BenchMode.parse("jvm-simd")
        if (available == null) {
            assertFailsWith<IllegalArgumentException> { resolveEngine(mode) }
            return
        }

        val engine = resolveEngine(mode)

        assertTrue(engine === available, "jvm-simd resolved an engine other than the Vector API one")
        assertEquals("jvm-simd/${engine.name}", engineIdentity(mode.raw, engine))
    }

    /**
     * Policy arms name the selection they measure rather than following the shared default, so a row keeps
     * its meaning when the default changes and is never read as a measurement of an exact arm.
     */
    @Test
    fun `owned and automatic modes resolve their named selections`() {
        if (ModuleLayer.boot().findModule("jdk.incubator.vector").isEmpty) {
            for (mode in listOf("jvm-owned", "jvm-auto")) {
                assertFailsWith<IllegalStateException> { resolveEngine(BenchMode.parse(mode)) }
            }
            return
        }

        val owned = resolveEngine(BenchMode.parse("jvm-owned"))
        val automatic = resolveEngine(BenchMode.parse("jvm-auto"))

        val simd = KoblasEngine.simd
        val expectedOwned = if (simd == null) "scalar" else "owned"
        assertEquals("jvm-owned/$expectedOwned", engineIdentity("jvm-owned", owned))
        assertTrue(owned.vendor == null, "the owned arm loaded a host library")
        if (simd == null) assertTrue(owned === KoblasEngine.scalar)
        assertTrue(engineIdentity("jvm-auto", automatic).startsWith("jvm-auto/${automatic.name}"))
        assertTrue(
            automatic.name.startsWith("auto-") || (simd == null && automatic === KoblasEngine.scalar),
            automatic.name,
        )
    }

    @Test
    fun `automatic selection without SIMD requires the module to be absent`() {
        val mode = BenchMode.parse("jvm-auto-no-simd")
        if (ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent) {
            assertFailsWith<IllegalStateException> { resolveEngine(mode) }
        } else {
            val engine = resolveEngine(mode)
            assertTrue(engine.roles?.vectors?.id != "jvm-simd", engineIdentity(mode.raw, engine))
            assertTrue(engineIdentity(mode.raw, engine).startsWith("jvm-auto-no-simd/"))
        }
    }

    @Test
    fun `unknown mode fails instead of selecting a fallback`() {
        assertFailsWith<IllegalArgumentException> { BenchMode.parse("openblas") }
        assertFailsWith<IllegalStateException> { resolveEngine(BenchMode.parse("native")) }
    }
}
