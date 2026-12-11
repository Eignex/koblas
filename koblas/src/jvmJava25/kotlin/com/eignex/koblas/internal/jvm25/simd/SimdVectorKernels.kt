package com.eignex.koblas.internal.jvm25.simd

import com.eignex.koblas.*
import com.eignex.koblas.EngineImplementation.*
import com.eignex.koblas.internal.engine.KernelSet
import com.eignex.koblas.internal.kernels.*
import com.eignex.koblas.internal.kernels.VectorKernels
import com.eignex.koblas.internal.kernels.scalar.dense.*
import kotlin.math.sqrt

/** The JVM resolves the optional module at launch. Looking it up does not load its vector classes. */
internal val simdAvailable: Boolean = ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent

/** Only supplied operations are capabilities; the composer supplies other providers. */
private object SimdVectorLeaves : VectorKernels {
    override val id: String = "jvm-simd"
    override val implementations = setOf(Dot, Sum, Nrm2, Iamax, Asum, Axpy)
    override val usesRuntimeVectorGeometry: Boolean get() = true
    override val maximumRuntimeVectorMinimum = maximumDoubleVectorLanes(simdOsArch)
    override fun dynamicAttribution(implementation: EngineImplementation): Boolean = implementation == Nrm2
    override fun requiresUnitStride(implementation: EngineImplementation): Boolean = true
    override fun minimumLength(implementation: EngineImplementation): Int = SimdVectorOps.lanes()

    override val name: String get() = Description.name

    private object Description {
        val name = "simd(${SimdVectorOps.lanes()} lanes)"
    }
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
        return if (squares.isFinite() && squares >= MIN_NORMAL) {
            sqrt(squares)
        } else {
            rescaledEuclideanNorm(v, vOff, vStride, len, squares)
        }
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
    object : KernelSet(SimdVectorLeaves, SimdIndexedKernels) {
        override val panels: PanelKernels get() = SimdPanelKernels
        override val products: PackedProductKernels get() = SimdProductKernels
        override val triangular: TriangularKernels get() = SimdTriangularKernels
    }
}
