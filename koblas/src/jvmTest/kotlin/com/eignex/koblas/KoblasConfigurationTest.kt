package com.eignex.koblas

import java.net.URLClassLoader
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertSame

class KoblasConfigurationTest {
    @Test
    fun `programmatic override replaces the default engine`() = isolated("owned") { loader ->
        val facade = loader.loadClass("com.eignex.koblas.Koblas")
        val scalar = KoblasEngine.scalar
        facade.getMethod("setDefault", KoblasEngine::class.java).invoke(null, scalar)

        val current = defaultEngine(loader)
        assertSame(scalar, current)
        val v = doubleArrayOf(1.0, -2.0, 3.0)
        assertEquals(6.0, current.asum(3, v))
        assertEquals(14.0, current.dot(3, v, v))
    }

    @Test
    fun `launch and programmatic selections have equivalent coverage`() {
        val names = listOf("scalar", "simd", "owned", "auto", "invalid", " ") + Vendor.entries.map { it.vendorName }
        for (name in names) {
            isolated(name) { loader ->
                val selection = runCatching { KoblasEngine.select(name) }
                val launch = runCatching { defaultEngine(loader) }
                if (selection.isFailure) {
                    val initialization = assertIs<ExceptionInInitializerError>(launch.exceptionOrNull())
                    assertEquals(selection.exceptionOrNull()?.javaClass, initialization.cause?.javaClass)
                    assertEquals(selection.exceptionOrNull()?.message, initialization.cause?.message)
                    Vendor.entries.firstOrNull { it.vendorName == name }?.let { vendor ->
                        assertNull(KoblasEngine.vendor(vendor))
                        println("SKIPPED: ${vendor.vendorName} unavailable; fake providers cover vendor fallback")
                    }
                } else {
                    val selected = selection.getOrThrow()
                    assertEquivalent(selected, launch.getOrThrow())
                    Vendor.entries.firstOrNull { it.vendorName == name }?.let { vendor ->
                        assertEquivalent(selected, requireNotNull(KoblasEngine.vendor(vendor)))
                    }
                }
            }
        }
    }

    @Test
    fun `environment selection uses the same programmatic resolver`() = isolated(null) { loader ->
        val selected = KoblasEngine.select(System.getenv("KOBLAS_ENGINE") ?: "owned")

        assertEquivalent(selected, defaultEngine(loader))
    }

    @Test
    fun `JVM launch property selects the scalar engine`() = isolated("scalar") { loader ->
        val scalar = loader.loadClass("com.eignex.koblas.KoblasEngine").getMethod("getScalar").invoke(null)

        val engine = loader.loadClass("com.eignex.koblas.Koblas").getMethod("getDefault").invoke(null)

        assertSame(scalar, engine)
    }

    @Test
    fun `invalid launch settings fail before a programmatic override`() = isolated("invalid") { loader ->
        val facade = loader.loadClass("com.eignex.koblas.Koblas")
        val engineType = loader.loadClass("com.eignex.koblas.KoblasEngine")
        val scalar = engineType.getMethod("getScalar").invoke(null)

        val initialization = assertFailsWith<ExceptionInInitializerError> {
            facade.getMethod("setDefault", engineType).invoke(null, scalar)
        }

        assertIs<IllegalArgumentException>(initialization.cause)
    }

    private fun defaultEngine(loader: ClassLoader): KoblasEngine = loader.loadClass("com.eignex.koblas.Koblas")
        .getMethod("getDefault").invoke(null) as KoblasEngine

    private fun assertEquivalent(selected: KoblasEngine, configured: KoblasEngine) {
        assertEquals(selected.name, configured.name)
        assertEquals(selected.vendor, configured.vendor)
        val vector = doubleArrayOf(1.0, -2.0, 3.0)
        assertEquals(KoblasEngine.scalar.asum(3, vector), selected.asum(3, vector))
        assertEquals(selected.asum(3, vector), configured.asum(3, vector))
        assertEquals(selected.dot(3, vector, vector), configured.dot(3, vector, vector))
    }

    // Each loader owns a fresh Koblas singleton so test order cannot configure another test's engine.
    private fun isolated(setting: String?, test: (ClassLoader) -> Unit) {
        val previous = System.getProperty("koblas.engine")
        if (setting == null) System.clearProperty("koblas.engine") else System.setProperty("koblas.engine", setting)
        try {
            val location = KoblasEngine::class.java.protectionDomain.codeSource.location
            object : URLClassLoader(arrayOf(location), javaClass.classLoader) {
                override fun loadClass(name: String, resolve: Boolean): Class<*> =
                    synchronized(getClassLoadingLock(name)) {
                        val type = if (name == "com.eignex.koblas.Koblas") {
                            findLoadedClass(name) ?: findClass(name)
                        } else {
                            super.loadClass(name, false)
                        }
                        if (resolve) resolveClass(type)
                        type
                    }
            }.use(test)
        } finally {
            if (previous == null) {
                System.clearProperty("koblas.engine")
            } else {
                System.setProperty("koblas.engine", previous)
            }
        }
    }
}
