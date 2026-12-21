package com.eignex.koblas

import com.eignex.koblas.*
import com.eignex.koblas.dense.*
import com.eignex.koblas.internal.engine.*
import com.eignex.koblas.internal.host.environmentVariableOrNull
import com.eignex.koblas.internal.kernels.*
import com.eignex.koblas.internal.kernels.scalar.ScalarPanelKernels
import com.eignex.koblas.internal.kernels.scalar.ScalarVectorKernels
import kotlin.test.*
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class KoblasEngineTest {
    @Test
    fun `typed vector calls use the chosen engine primitives`() {
        val leaf = object : VectorKernels {
            override val name = "recording"
            override val implementations = setOf(EngineImplementation.Asum)
            override fun asum(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Double {
                assertEquals(3, len)
                assertEquals(5, vOff)
                assertEquals(-2, vStride)
                return 42.0
            }
        }
        val view = DenseVector.wrap(DoubleArray(7), 5, 3, -2)

        assertEquals(42.0, engineWithKernels(vectors = leaf).asum(view))
    }

    @Test
    fun `typed reductions agree with scalar window references`() {
        for (engine in listOf(KoblasEngine.scalar, koblas)) {
            for (stride in intArrayOf(-2, 1, 2)) {
                val source = vectorView(stride)
                val other = vectorView(-stride)
                val scalar = KoblasEngine.scalar

                assertReductionAgreesWithReference(
                    scalar.vectors.dot(
                        source.values, source.offset, other.values, other.offset, 3, stride, -stride,
                    ),
                    engine.dot(source, other),
                )
                assertReductionAgreesWithReference(
                    scalar.vectors.nrm2(source.values, source.offset, 3, stride),
                    engine.nrm2(source),
                )
                assertReductionAgreesWithReference(
                    scalar.vectors.asum(source.values, source.offset, 3, stride),
                    engine.asum(source),
                )
                assertEquals(scalar.vectors.iamax(
                    source.values, source.offset, 3, stride,
                ), engine.iamax(source))
            }
        }
    }

    @Test
    fun `typed vector mutations preserve padding and agree with scalar windows`() {
        for (operation in listOf("scale", "axpy", "copy", "rot", "swap")) {
            for (stride in intArrayOf(-2, 1, 2)) {
                val x = vectorView(stride)
                val y = vectorView(-stride)
                val expectedX = x.values.copyOf()
                val expectedY = y.values.copyOf()
                val scalar = KoblasEngine.scalar
                when (operation) {
                    "scale" -> scalar.vectors.scale(expectedX, x.offset, -2.0, 3, stride)
                    "axpy" -> scalar.vectors.axpy(
                        expectedY, y.offset, 0.75, expectedX, x.offset, 3, -stride, stride,
                    )
                    "copy" -> scalar.vectors.copy(
                        expectedX, x.offset, expectedY, y.offset, 3, stride, -stride,
                    )
                    "rot" -> scalar.vectors.rot(
                        expectedX, x.offset, expectedY, y.offset, 3, 0.6, 0.8, stride, -stride,
                    )
                    "swap" -> scalar.vectors.swap(
                        expectedX, x.offset, expectedY, y.offset, 3, stride, -stride,
                    )
                }

                when (operation) {
                    "scale" -> koblas.scale(x, -2.0)
                    "axpy" -> koblas.axpy(0.75, x, y)
                    "copy" -> koblas.copy(x, y)
                    "rot" -> koblas.rot(x, y, 0.6, 0.8)
                    "swap" -> koblas.swap(x, y)
                }

                assertVectorAgreesWithReference(expectedX, x.values)
                assertVectorAgreesWithReference(expectedY, y.values)
            }
        }
    }

    @Test
    fun `typed matrix vector calls preserve views across transposes and strides`() {
        val dense = DenseMatrix.ofRows(
            arrayOf(
                doubleArrayOf(2.0, 0.0, 0.0),
                doubleArrayOf(1.0, 3.0, 0.0),
                doubleArrayOf(-1.0, 2.0, 4.0),
            ),
        )
        for (transpose in booleanArrayOf(false, true)) {
            for (stride in intArrayOf(-2, 1, 2)) {
                for (operation in listOf("gemv", "symv", "trsv", "trmv")) {
                    val x = vectorView(stride)
                    val y = vectorView(-stride)
                    val expectedX = x.values.copyOf()
                    val expectedY = y.values.copyOf()
                    val referenceX = DenseVector.wrap(expectedX, x.offset, x.size, stride)
                    val referenceY = DenseVector.wrap(expectedY, y.offset, y.size, -stride)
                    val scalar = KoblasEngine.scalar
                    when (operation) {
                        "gemv" -> scalar.gemv(0.75, dense, referenceX, -0.5, referenceY, transpose = transpose)
                        "symv" -> scalar.symv(0.75, dense, referenceX, -0.5, referenceY, lower = true)
                        "trsv" -> scalar.trsv(dense, referenceX, lower = true, transpose = transpose)
                        "trmv" -> scalar.trmv(dense, referenceX, lower = true, transpose = transpose)
                    }

                    when (operation) {
                        "gemv" -> koblas.gemv(0.75, dense, x, -0.5, y, transpose)
                        "symv" -> koblas.symv(0.75, dense, x, -0.5, y)
                        "trsv" -> koblas.trsv(dense, x, true, transpose)
                        "trmv" -> koblas.trmv(dense, x, true, transpose)
                    }

                    assertVectorAgreesWithReference(expectedX, x.values)
                    assertVectorAgreesWithReference(expectedY, y.values)
                }
            }
        }
    }

    @Test
    fun `typed rank updates preserve matrix view padding`() {
        for (operation in listOf("ger", "syr", "syr2")) {
            val backing = DenseMatrix.ofRows(Array(5) { i -> DoubleArray(5) { j -> (i + j) * 0.25 } })
            val region = backing.view(1, 1, 3, 3)
            val expected = DenseMatrix.wrap(5, 5, backing.values.copyOf())
            val expectedRegion = expected.view(1, 1, 3, 3)
            val x = vectorView(-2)
            val y = vectorView(2)
            when (operation) {
                "ger" -> KoblasEngine.scalar.ger(0.75, x, y, expectedRegion)
                "syr" -> KoblasEngine.scalar.syr(0.75, x, expectedRegion, lower = false)
                "syr2" -> KoblasEngine.scalar.syr2(0.75, x, y, expectedRegion, lower = false)
            }

            when (operation) {
                "ger" -> koblas.ger(0.75, x, y, region)
                "syr" -> koblas.syr(0.75, x, region, false)
                "syr2" -> koblas.syr2(0.75, x, y, region, false)
            }

            assertVectorAgreesWithReference(expected.values, backing.values)
        }
    }

    @Test
    fun `typed matrix vector calls validate logical sizes before writing`() {
        val a = DenseMatrix.diagonal(3)
        val short = DenseVector.wrap(DoubleArray(10) { 7.0 }, 0, 2)
        val full = DenseVector.zero(3)
        val expected = short.values.copyOf()

        assertFailsWith<IllegalArgumentException> { koblas.gemv(0.0, a, full, 0.0, short) }
        assertFailsWith<IllegalArgumentException> { koblas.symv(0.0, a, short, 0.0, full) }
        assertFailsWith<IllegalArgumentException> { koblas.ger(0.0, full, short, a) }
        assertFailsWith<IllegalArgumentException> { koblas.syr(0.0, short, a) }
        assertFailsWith<IllegalArgumentException> { koblas.syr2(0.0, full, short, a) }
        assertFailsWith<IllegalArgumentException> { koblas.trsv(a, short, true) }
        assertFailsWith<IllegalArgumentException> { koblas.trmv(a, short, true) }
        assertContentEquals(expected, short.values)
    }

    @Test
    fun `typed matrix vector zero multipliers skip poisoned inputs`() {
        val dense = DenseMatrix.wrap(2, 2, DoubleArray(4) { Double.NaN })
        val x = DenseVector.wrap(DoubleArray(5) { Double.NaN }, 3, 2, -2)
        val y = DenseVector.wrap(DoubleArray(5) { Double.NaN }, 1, 2, 2)

        koblas.gemv(0.0, dense, x, 0.0, y)

        assertContentEquals(doubleArrayOf(0.0, 0.0), y.toDoubleArray())
        assertTrue(y.values[0].isNaN())
        assertTrue(y.values[2].isNaN())
        assertTrue(y.values[4].isNaN())
    }

    private fun vectorView(stride: Int): DenseVector {
        val offset = if (stride > 0) 1 else 1 - 2 * stride
        return DenseVector.wrap(DoubleArray(8) { -7.0 }, offset, 3, stride).also { vector ->
            for (i in 0 until 3) vector[i] = i * 0.75 - 1.0
        }
    }

    private fun assertVectorAgreesWithReference(expected: DoubleArray, actual: DoubleArray) {
        assertClose(expected, actual, "typed engine vector")
    }

    private fun assertReductionAgreesWithReference(expected: Double, actual: Double) {
        assertClose(expected, actual, "typed engine reduction")
    }

    private val partial = object : VectorKernels {
        override val name = "partial"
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
            var sum = 0.0
            for (i in 0 until len) sum += a[aOff + i * aStride] * b[bOff + i * bStride]
            return sum
        }
    }

    @Test
    fun `a partial provider never inherits portable arithmetic`() {
        val host = RecordingBlas(implementations = setOf(EngineImplementation.Dot))
        val exact = exactHostEngine(host)
        assertFailsWith<UnsupportedOperationException> { partial.asum(doubleArrayOf(1.0), 0, 1) }
        assertFailsWith<UnsupportedOperationException> { exact.productProvider.tileRows }
        assertNull(exact.implementationFor(EngineImplementation.Asum, 1))
    }

    @Test
    fun `exact built in engines do not resolve a host library`() {
        assertEquals(null, KoblasEngine.scalar.vendor)
        assertEquals(null, KoblasEngine.simd?.vendor)
        assertEquals(null, KoblasEngine.owned.vendor)
        assertEquals(KoblasEngine.select("owned").name, KoblasEngine.owned.name)
        assertEquals(KoblasEngine.select("auto").name, KoblasEngine.auto.name)
        assertEquals(KoblasEngine.select("auto").vendor, KoblasEngine.auto.vendor)
    }

    @Test
    fun `compact contiguous overloads agree with full window signatures`() {
        val x = doubleArrayOf(1.5, -2.0, 3.25)
        val y = doubleArrayOf(-0.5, 4.0, 1.0)
        assertEquals(koblas.dot(3, x, y, 0, 1, 0, 1), koblas.dot(3, x, y))
        assertEquals(koblas.nrm2(3, x, 0, 1), koblas.nrm2(3, x))
        assertEquals(koblas.asum(3, x, 0, 1), koblas.asum(3, x))
        assertEquals(koblas.iamax(3, x, 0, 1), koblas.iamax(3, x))

        val s1 = x.copyOf()
        val s2 = x.copyOf()
        koblas.scale(3, 2.5, s1, 0, 1)
        koblas.scale(3, 2.5, s2)
        assertContentEquals(s1, s2)

        val a1 = y.copyOf()
        val a2 = y.copyOf()
        koblas.axpy(3, 0.75, x, a1, 0, 1, 0, 1)
        koblas.axpy(3, 0.75, x, a2)
        assertContentEquals(a1, a2)

        val c1 = DoubleArray(3)
        val c2 = DoubleArray(3)
        koblas.copy(3, x, c1, 0, 1, 0, 1)
        koblas.copy(3, x, c2)
        assertContentEquals(c1, c2)

        val swX1 = x.copyOf()
        val swY1 = y.copyOf()
        val swX2 = x.copyOf()
        val swY2 = y.copyOf()
        koblas.swap(3, swX1, swY1, 0, 1, 0, 1)
        koblas.swap(3, swX2, swY2)
        assertContentEquals(swX1, swX2)
        assertContentEquals(swY1, swY2)

        val rX1 = x.copyOf()
        val rY1 = y.copyOf()
        val rX2 = x.copyOf()
        val rY2 = y.copyOf()
        koblas.rot(3, rX1, rY1, 0.6, 0.8, 0, 1, 0, 1)
        koblas.rot(3, rX2, rY2, 0.6, 0.8)
        assertContentEquals(rX1, rX2)
        assertContentEquals(rY1, rY2)

        val m = doubleArrayOf(2.0, 1.0, -1.0, 0.5, 3.0, 2.0, -0.25, 1.5, 4.0)
        val gemv1 = y.copyOf()
        val gemv2 = y.copyOf()
        koblas.gemv(3, 3, 1.25, m, x, -0.5, gemv1, false, 0, 3, 0, 1, 0, 1)
        koblas.gemv(3, 3, 1.25, m, x, -0.5, gemv2)
        assertClose(gemv1, gemv2, "compact gemv")

        val symv1 = y.copyOf()
        val symv2 = y.copyOf()
        koblas.symv(3, 1.25, m, x, -0.5, symv1, true, 0, 3, 0, 1, 0, 1)
        koblas.symv(3, 1.25, m, x, -0.5, symv2)
        assertClose(symv1, symv2, "compact symv")

        val ger1 = m.copyOf()
        val ger2 = m.copyOf()
        koblas.ger(3, 3, 0.5, x, y, ger1, 0, 1, 0, 1, 0, 3)
        koblas.ger(3, 3, 0.5, x, y, ger2)
        assertClose(ger1, ger2, "compact ger")

        val syr1 = m.copyOf()
        val syr2 = m.copyOf()
        koblas.syr(3, 0.5, x, syr1, true, 0, 1, 0, 3)
        koblas.syr(3, 0.5, x, syr2)
        assertClose(syr1, syr2, "compact syr")

        val syr21 = m.copyOf()
        val syr22 = m.copyOf()
        koblas.syr2(3, 0.5, x, y, syr21, true, 0, 1, 0, 1, 0, 3)
        koblas.syr2(3, 0.5, x, y, syr22)
        assertClose(syr21, syr22, "compact syr2")

        val trsv1 = x.copyOf()
        val trsv2 = x.copyOf()
        koblas.trsv(3, m, trsv1, true, false, false, 0, 3, 0, 1)
        koblas.trsv(3, m, trsv2, true)
        assertClose(trsv1, trsv2, "compact trsv")

        val trmv1 = x.copyOf()
        val trmv2 = x.copyOf()
        koblas.trmv(3, m, trmv1, true, false, false, 0, 3, 0, 1)
        koblas.trmv(3, m, trmv2, true)
        assertClose(trmv1, trmv2, "compact trmv")

        val b = doubleArrayOf(1.0, -1.0, 2.0, 0.5, 2.5, -0.75, 3.0, 0.0, 1.5)
        val gemm1 = DoubleArray(9) { it * 0.25 }
        val gemm2 = gemm1.copyOf()
        koblas.gemm(3, 3, 3, 1.5, m, false, b, false, -0.5, gemm1, 0, 3, 0, 3, 0, 3)
        koblas.gemm(3, 3, 3, 1.5, m, false, b, false, -0.5, gemm2)
        assertClose(gemm1, gemm2, "compact gemm")

        val gemmt1 = DoubleArray(9) { it * 0.25 }
        val gemmt2 = gemmt1.copyOf()
        koblas.gemmt(3, 3, 1.5, m, false, b, false, -0.5, gemmt1, true, 0, 3, 0, 3, 0, 3)
        koblas.gemmt(3, 3, 1.5, m, false, b, false, -0.5, gemmt2)
        assertClose(gemmt1, gemmt2, "compact gemmt")

        val symm1 = DoubleArray(9) { it * 0.25 }
        val symm2 = symm1.copyOf()
        koblas.symm(3, 3, 1.5, m, b, -0.5, symm1, true, false, 0, 3, 0, 3, 0, 3)
        koblas.symm(3, 3, 1.5, m, b, -0.5, symm2)
        assertClose(symm1, symm2, "compact symm")

        val syrk1 = DoubleArray(9) { it * 0.25 }
        val syrk2 = syrk1.copyOf()
        koblas.syrk(3, 3, 1.5, m, false, -0.5, syrk1, true, 0, 3, 0, 3)
        koblas.syrk(3, 3, 1.5, m, false, -0.5, syrk2)
        assertClose(syrk1, syrk2, "compact syrk")

        val syr2k1 = DoubleArray(9) { it * 0.25 }
        val syr2k2 = syr2k1.copyOf()
        koblas.syr2k(3, 3, 1.5, m, b, false, -0.5, syr2k1, true, 0, 3, 0, 3, 0, 3)
        koblas.syr2k(3, 3, 1.5, m, b, false, -0.5, syr2k2)
        assertClose(syr2k1, syr2k2, "compact syr2k")

        val trsm1 = b.copyOf()
        val trsm2 = b.copyOf()
        koblas.trsm(3, 3, m, trsm1, true, false, false, false, 1.0, 0, 3, 0, 3)
        koblas.trsm(3, 3, m, trsm2, true)
        assertClose(trsm1, trsm2, "compact trsm")

        val trmm1 = b.copyOf()
        val trmm2 = b.copyOf()
        koblas.trmm(3, 3, m, trmm1, true, false, false, false, 1.0, 0, 3, 0, 3)
        koblas.trmm(3, 3, m, trmm2, true)
        assertClose(trmm1, trmm2, "compact trmm")

        assertFailsWith<IllegalArgumentException> { koblas.dot(4, x, y) }
        assertFailsWith<IllegalArgumentException> { koblas.asum(-1, x) }
    }

    @Test
    fun `exact SIMD uses supplied kernels from their intrinsic minimum length`() {
        val simd = KoblasEngine.simd ?: return
        val leaf = requireNotNull(simd.roles).vectors

        assertEquals(
            leaf.name,
            simd.implementationFor(EngineImplementation.Iamax, leaf.minimumLength(EngineImplementation.Iamax)),
        )
    }

    // Kotlin/Native can still compose whole host calls over the owned matrix backends, which is checked
    // separately; the desktop JVM default with the Vector API is checked by JvmBackendTest.
    @Test
    fun `without the Vector API the owned matrix backends are portable`() {
        if (KoblasEngine.simd != null) return

        assertEquals(ScalarPanelKernels.name, koblas.panelProvider.implementationFor(PanelWork.RankUpdate, WIDE, 4))
    }

    /** Below any arm's threshold the call overhead outweighs the arithmetic, so the portable loop runs. */
    @Test
    fun `a single entry call stays with the portable kernels`() {
        assertEquals(ScalarVectorKernels.name, koblas.implementationFor(EngineImplementation.Dot, 1))
    }

    @Test
    fun `explicitly required vendor libraries must pass the loader checks`() {
        val requested = environmentVariableOrNull("KOBLAS_REQUIRE_VENDORS") ?: return
        for (name in requested.split(',')) {
            val vendor = assertNotNull(
                Vendor.entries.singleOrNull { it.name.equals(name.trim(), ignoreCase = true) },
                "Unknown required vendor: $name",
            )

            assertNotNull(
                KoblasEngine.exactVendor(vendor),
                "Required ${vendor.vendorName} failed to load or pass ABI and thread checks",
            )
        }
    }

    @Test
    fun `exact vendor providers keep roles null`() {
        val engine = installed() ?: return skipped("exact vendor separation")

        assertNull(engine.roles)
    }

    @Test
    fun `two instances of one vendor are independent of each other`() {
        val first = installed() ?: return skipped("independent instances")
        val second = assertNotNull(
            KoblasEngine.exactVendor(requireNotNull(first.vendor)),
            "the same vendor failed to open twice",
        )

        assertTrue(first !== second, "opening a vendor twice returned one shared instance")
        assertEquals(first.vendor, second.vendor)
        assertEquals(first.host?.libraryPath, second.host?.libraryPath)
        assertEquals(first.host?.implementations, second.host?.implementations)

        // Using one must not disturb the other: both compute the same answer from the same operands.
        val x = DenseVector.wrap(doubleArrayOf(1.0, 2.0, 3.0, 4.0))
        assertEquals(
            first.vectors.dot(x.values, 0, x.values, 0, x.size),
            second.vectors.dot(x.values, 0, x.values, 0, x.size),
        )
    }

    private fun installed(): KoblasEngine? = Vendor.entries.firstNotNullOfOrNull { KoblasEngine.exactVendor(it) }

    private fun skipped(what: String) {
        println("SKIPPED: no CBLAS library installed; $what was not verified on this host")
    }

    @Test
    fun `the owned and automatic level one kernels agree with the scalar loops`() =
        selectableDefaults.forEach(::assertLevel1KernelsAgreeWithReference)

    @Test
    fun `the owned and automatic scaling agrees with the reference across windows`() =
        selectableDefaults.forEach(::assertScaleAgreesWithReference)

    @Test
    fun `the owned and automatic reductions agree with the scalar loops`() =
        selectableDefaults.forEach(::assertReductionsAgreeWithReference)

    @Test
    fun `the owned and automatic norm agrees with the scalar oracle at extreme magnitudes`() =
        selectableDefaults.forEach(::assertNormExtremesAgreeWithReference)

    @Test
    fun `the owned and automatic norm agrees with the scalar oracle across offsets and lengths`() =
        selectableDefaults.forEach(::assertNormWindowsAgreeWithReference)

    @Test
    fun `the owned and automatic iamax honours its contract`() =
        selectableDefaults.forEach(::assertIamaxHonoursItsContract)

    @Test
    fun `the owned and automatic swap agrees with the scalar loop`() =
        selectableDefaults.forEach(::assertSwapAgreesWithReference)

    @Test
    fun `the owned and automatic rot kernel agrees with the portable one`() =
        selectableDefaults.forEach(::assertRotKernelAgreesWithReference)

    // The KoblasEngine.axpy contract: a zero alpha returns without evaluating the products, so infinity
    // times zero never reaches the destination.
    @Test
    fun `a zero alpha axpy evaluates no product`() {
        val x = DoubleArray(64) { Double.POSITIVE_INFINITY }
        val y = DoubleArray(64)

        koblas.vectors.axpy(y, 0, 0.0, x, 0, 64)

        assertContentEquals(DoubleArray(64), y, "zero axpy evaluated infinity times zero")
    }

    /**
     * A caller walking a matrix reaches its last row or column with an empty tail, so every routine here is
     * called with a zero length. Each must read nothing and return the identity.
     */
    @Test
    fun `every default kernel accepts a zero length run`() {
        val v = doubleArrayOf(1.0, 2.0, 3.0)

        val dot = koblas.vectors.dot(v, 3, v, 3, 0)
        val nrm2 = koblas.vectors.nrm2(v, 3, 0)
        val asum = koblas.vectors.asum(v, 3, 0)
        val iamax = koblas.vectors.iamax(v, 3, 0)
        koblas.vectors.axpy(v, 3, 2.0, v, 3, 0)
        koblas.vectors.scale(v, 3, 2.0, 0)
        koblas.vectors.swap(v, 3, v, 3, 0)

        assertEquals(0.0, dot, "dot over nothing")
        assertEquals(0.0, nrm2, "nrm2 over nothing")
        assertEquals(0.0, asum, "asum over nothing")
        assertEquals(-1, iamax, "iamax over nothing")
        assertEquals(listOf(1.0, 2.0, 3.0), v.toList(), "a zero-length write touched the vector")
    }

    /** Equal runs are staged before the vendor call, without changing arithmetic providers. */
    @Test
    fun `an aliased rotation stays on the selected vendor`() {
        val arm = automatic.implementationFor(EngineImplementation.Rot, LONG_COLUMN)
        if (automatic.host?.name != arm) {
            println("SKIPPED: no measured host profile routes rotation to a binding on this host")
            return
        }
        val values = DoubleArray(LONG_COLUMN) { (it - 17) / 13.0 }
        val expected = values.copyOf()
        KoblasEngine.scalar.vectors.rot(expected, 0, expected, 0, LONG_COLUMN, 0.75, -0.25)

        automatic.vectors.rot(values, 0, values, 0, LONG_COLUMN, 0.75, -0.25)

        assertEquals(arm, automatic.implementationFor(EngineImplementation.Rot, LONG_COLUMN))
        assertClose(expected, values, "aliased vendor rotation")
    }

    private companion object {
        /** Wider than any arm's crossover, so the accelerated one is reached if there is one. */
        const val WIDE = 1 shl 16

        /** Past the Native Level 1 crossover, so a contiguous rotation could reach the library. */
        const val LONG_COLUMN = 256

        /** Opened once, since each selection looks up and admits a host library again. */
        val automatic: KoblasEngine = KoblasEngine.select("auto")

        /** The default and the vendor-composing selection, which share owned kernels below every cutoff. */
        val selectableDefaults: List<KoblasEngine> = listOf(koblas, automatic)
    }
}
