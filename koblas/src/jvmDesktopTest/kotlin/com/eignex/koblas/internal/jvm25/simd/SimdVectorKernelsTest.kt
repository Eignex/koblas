package com.eignex.koblas.internal.jvm25.simd

import com.eignex.koblas.*
import com.eignex.koblas.dense.*
import com.eignex.koblas.internal.engine.*
import com.eignex.koblas.internal.kernels.scalar.ScalarVectorKernels
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

private val selectedBackend = KoblasEngine.simd ?: KoblasEngine.scalar

/**
 * Checks per-operation routing on the Vector API arm. Reductions and AXPY use explicit vector kernels;
 * other elementwise operations use Kotlin loops that HotSpot vectorises. Routes distinguish these bodies
 * even when their numerical results agree.
 */
class SimdVectorKernelsTest {
    private val kernels = selectedBackend

    private fun reached(operation: EngineImplementation, length: Int): String? =
        kernels.implementationFor(operation, length, contiguous = true)

    @Test
    fun `reductions reach the vector kernel once there are lanes to fill`() {
        if (!simdAvailable) return skipped()

        for (operation in listOf(EngineImplementation.Dot, EngineImplementation.Sum, EngineImplementation.Asum)) {
            assertEquals(
                simdKernels.vectors.name,
                reached(operation, WIDE),
                "$operation stayed scalar at $WIDE",
            )
        }
    }

    @Test
    fun `elementwise operations without vector bodies stay with the portable loops`() {
        if (!simdAvailable) return skipped()

        for (operation in listOf(
            EngineImplementation.Scale,
            EngineImplementation.Swap,
            EngineImplementation.Rot,
        )) {
            assertEquals(ScalarVectorKernels.name, reached(operation, WIDE), "$operation named a vector kernel")
        }
    }

    @Test
    fun `contiguous axpy has an explicit vector path`() {
        if (!simdAvailable) return skipped()

        assertEquals(
            simdKernels.vectors.name,
            reached(EngineImplementation.Axpy, WIDE),
        )
        assertLevel1KernelsAgreeWithReference(kernels)
    }

    @Test
    fun `contiguous copy agrees with the scalar reference across windows`() {
        if (!simdAvailable) return skipped()

        for (engine in listOf(KoblasEngine.scalar, kernels)) assertCopyAgreesWithReference(engine)
    }

    @Test
    fun `copy retains bulk array copy across window lengths`() {
        if (!simdAvailable) return skipped()

        for (length in listOf(64, 4095, 4096, 4097, 8192, 8193, 1048576)) {
            assertEquals(ScalarVectorKernels.name, reached(EngineImplementation.Copy, length))
        }
        assertEquals(
            ScalarVectorKernels.name,
            kernels.implementationFor(EngineImplementation.Copy, 4096, contiguous = false),
        )
    }

    @Test
    fun `the standard index search observes its configured crossover`() {
        if (!simdAvailable) return skipped()
        val tuning = EngineTuning(EngineRuntime.Jvm, hostPlatform(), null)
        val tuned = standardEngine(EngineRuntime.Jvm, vendorLookup = false)
        val minimum = tuning.simdMinimum(EngineImplementation.Iamax)

        assertEquals(ScalarVectorKernels.name, tuned.implementationFor(EngineImplementation.Iamax, minimum - 1))
        assertEquals(simdKernels.vectors.name, tuned.implementationFor(EngineImplementation.Iamax, minimum))
    }

    @Test
    fun `a strided run is scalar work whatever the operation`() {
        if (!simdAvailable) return skipped()

        for (operation in EngineImplementation.entries.filter { it.vector }) {
            assertEquals(
                ScalarVectorKernels.name,
                kernels.implementationFor(operation, WIDE, contiguous = false),
                "$operation named a vector kernel for a strided run",
            )
        }
    }

    @Test
    fun `norm agrees with the scalar reference when subnormal squares add to a normal sum`() {
        val simd = KoblasEngine.simd ?: return skipped()
        val input = DoubleArray(65_536) { 6e-157 }
        val expected = KoblasEngine.scalar.nrm2(input.size, input)

        val actual = simd.nrm2(input.size, input)

        assertNormAgreesWithReference(expected, actual)
    }

    private fun assertNormAgreesWithReference(expected: Double, actual: Double) =
        assertEquals(expected, actual, absoluteTolerance = expected * 1e-12)

    @Test
    fun `the norm answers with its values rather than its width`() {
        if (!simdAvailable) return skipped()

        // The squared sum is tried first and abandoned when it leaves the normal range, so no kernel can be
        // named from the width alone.
        assertTrue(reached(EngineImplementation.Nrm2, WIDE) == null)
    }

    private fun skipped() {
        println("SKIPPED: the Vector API module did not resolve, so there is no arm to ask")
    }

    private companion object {
        /** Wider than any crossover here, so a kernel that exists is reached. */
        const val WIDE = 1024
    }

    @Test
    fun `simd iamax honours its contract across windows`() {
        val simd = KoblasEngine.simd ?: return
        assertIamaxHonoursItsContract(simd)
    }
}
