package com.eignex.koblas.internal.jvm25.simd

import com.eignex.koblas.KoblasEngine
import com.eignex.koblas.dense.assertReductionsAgreeWithReference
import com.eignex.koblas.koblas
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertSame

/** Effective compiler flags are fixed at launch, so exercise each policy in a fresh packaged JVM. */
internal object SimdSelectionCheck {
    @JvmStatic
    fun main(args: Array<String>) {
        val expectedSimd = args.single().toBooleanStrict()
        val default = koblas
        val simd = KoblasEngine.simd
        val owned = KoblasEngine.select("owned")
        val automatic = KoblasEngine.select("auto")

        assertEquals(expectedSimd, simd != null)
        val expectedRoles = (simd ?: KoblasEngine.scalar).roles
        assertSame(expectedRoles, owned.roles)
        assertSame(expectedRoles, default.roles)
        assertSame(expectedRoles, automatic.roles)
        assertNull(owned.vendor)
        if (simd == null) {
            assertSame(KoblasEngine.scalar, owned)
            assertFailsWith<IllegalStateException> { KoblasEngine.select("simd") }
        } else {
            assertSame(simd, KoblasEngine.select("simd"))
        }
        assertReductionsAgreeWithReference(default)
        println("SIMD available=$expectedSimd; owned=${owned.name}; automatic=${automatic.name}")
    }
}
