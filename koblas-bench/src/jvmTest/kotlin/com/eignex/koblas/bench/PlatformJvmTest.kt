package com.eignex.koblas.bench

import com.eignex.koblas.*
import com.eignex.koblas.KoblasEngine
import kotlin.test.Test
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class PlatformJvmTest {
    @Test
    fun `jvm scalar mode resolves the exact built in engine`() {
        val (engine, identity) = resolveEngine("jvm-scalar")

        assertTrue(identity.startsWith("jvm-scalar/scalar"), identity)
        assertTrue(engine === KoblasEngine.scalar)
    }

    @Test
    fun `jvm simd mode resolves the vector api engine or refuses to stand in for it`() {
        val available = KoblasEngine.simd
        if (available == null) {
            assertFailsWith<IllegalArgumentException> { resolveEngine("jvm-simd") }
            return
        }

        val (engine, identity) = resolveEngine("jvm-simd")

        assertTrue(engine === available, "jvm-simd resolved an engine other than the Vector API one")
        assertTrue(identity.startsWith("jvm-simd/${engine.name}/"), identity)
    }

    /**
     * Policy arms name the selection they measure rather than following the shared default, so a row keeps
     * its meaning when the default changes and is never read as a measurement of an exact arm.
     */
    @Test
    fun `owned and automatic modes resolve their named selections`() {
        if (ModuleLayer.boot().findModule("jdk.incubator.vector").isEmpty) {
            for (mode in listOf("jvm-owned", "jvm-auto")) assertFailsWith<IllegalStateException> { resolveEngine(mode) }
            return
        }

        val (owned, ownedIdentity) = resolveEngine("jvm-owned")
        val (automatic, automaticIdentity) = resolveEngine("jvm-auto")

        val simd = KoblasEngine.simd
        val expectedOwned = if (simd == null) "scalar" else "owned"
        assertTrue(ownedIdentity.startsWith("jvm-owned/$expectedOwned/"), ownedIdentity)
        assertTrue(owned.vendor == null, "the owned arm loaded a host library")
        if (simd == null) assertTrue(owned === KoblasEngine.scalar)
        assertTrue(automaticIdentity.startsWith("jvm-auto/${automatic.name}/"), automaticIdentity)
        assertTrue(automatic.name.startsWith("auto-") || simd == null && automatic === KoblasEngine.scalar, automatic.name)
    }

    @Test
    fun `automatic selection without SIMD requires the module to be absent`() {
        if (ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent) {
            assertFailsWith<IllegalStateException> { resolveEngine("jvm-auto-no-simd") }
            assertFailsWith<IllegalStateException> { resolveEngine("jvm-auto-openblas-no-simd") }
        } else {
            val (engine, identity) = resolveEngine("jvm-auto-no-simd")
            assertTrue(engine.roles?.vectors?.id != "jvm-simd", identity)
            assertTrue(identity.startsWith("jvm-auto-no-simd/"), identity)
        }
    }

    @Test
    fun `unknown mode fails instead of selecting a fallback`() {
        assertFailsWith<IllegalStateException> { resolveEngine("openblas") }
    }
}
