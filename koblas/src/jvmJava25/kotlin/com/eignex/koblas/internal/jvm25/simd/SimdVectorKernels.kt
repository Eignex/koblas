package com.eignex.koblas.internal.jvm25.simd

import com.eignex.koblas.internal.engine.EngineImplementation
import com.eignex.koblas.internal.engine.EngineImplementation.*
import com.eignex.koblas.internal.kernels.*
import com.eignex.koblas.internal.kernels.scalar.normFromSquares
import com.sun.management.HotSpotDiagnosticMXBean
import java.lang.management.ManagementFactory

/**
 * Vector API arithmetic needs C2 intrinsics to avoid allocating carriers in every iteration.
 * Check the runtime before constructing the vector kernels and initializing their species.
 */
internal val simdAvailable: Boolean =
    ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent && c2CompilationAvailable()

/** Use the effective VM flags, including the changes HotSpot makes for interpreted mode. */
private fun c2CompilationAvailable(): Boolean = runCatching {
    val vm = ManagementFactory.getPlatformMXBean(HotSpotDiagnosticMXBean::class.java)
    // Quick-only disables C2 independently of the tier ceiling and even with tiering disabled.
    vm.getVMOption("UseCompiler").value == "true" &&
        vm.getVMOption("CompilationMode").value != "quick-only" &&
        when (vm.getVMOption("TieredCompilation").value) {
            "false" -> true
            "true" -> vm.getVMOption("TieredStopAtLevel").value == "4"
            else -> false
        }
}.getOrDefault(false)

/** Only supplied operations are capabilities; the composer supplies other providers. */
private object SimdVectorLeaves : VectorKernels {
    override val id: String = "jvm-simd"
    override val implementations = setOf(Dot, Sum, Nrm2, Iamax, Asum, Axpy)
    override fun dynamicAttribution(implementation: EngineImplementation): Boolean = implementation == Nrm2
    override fun requiresUnitStride(implementation: EngineImplementation): Boolean = true
    override fun minimumLength(implementation: EngineImplementation): Int = SimdVectorOps.lanes()

    override val name: String = "simd(${SimdVectorOps.lanes()} lanes)"
    override fun dot(
        a: DoubleArray,
        aOff: Int,
        b: DoubleArray,
        bOff: Int,
        len: Int,
        aStride: Int,
        bStride: Int,
    ): Double {
        require(aStride == 1 && bStride == 1)
        return SimdVectorOps.dot(a, aOff, b, bOff, len)
    }
    override fun sum(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Double {
        require(vStride == 1)
        return SimdVectorOps.sum(v, vOff, len)
    }
    override fun asum(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Double {
        require(vStride == 1)
        return SimdVectorOps.asum(v, vOff, len)
    }
    override fun iamax(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Int {
        require(vStride == 1)
        return SimdVectorOps.iamax(v, vOff, len)
    }
    override fun nrm2(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Double {
        require(vStride == 1)
        val squares = SimdVectorOps.dot(v, vOff, v, vOff, len)
        return normFromSquares(v, vOff, vStride, len, squares)
    }

    @Suppress("LongParameterList")
    override fun axpy(
        y: DoubleArray,
        yOff: Int,
        alpha: Double,
        x: DoubleArray,
        xOff: Int,
        len: Int,
        yStride: Int,
        xStride: Int,
    ) {
        require(yStride == 1 && xStride == 1)
        SimdVectorOps.axpy(y, yOff, alpha, x, xOff, len)
    }
}

internal val simdKernels: KernelSet by lazy {
    object : KernelSet(SimdVectorLeaves) {
        override val panels: PanelKernels get() = SimdPanelKernels
        override val products: PackedProductKernels get() = SimdProductKernels
        override val triangular: TriangularKernels get() = SimdTriangularKernels
    }
}
