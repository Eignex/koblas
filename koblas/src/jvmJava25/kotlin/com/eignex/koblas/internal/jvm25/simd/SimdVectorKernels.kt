package com.eignex.koblas.internal.jvm25.simd

import com.eignex.koblas.internal.engine.EngineImplementation
import com.eignex.koblas.internal.engine.EngineImplementation.*
import com.eignex.koblas.internal.kernels.*
import com.eignex.koblas.internal.kernels.scalar.normFromSquares

internal val simdAvailable: Boolean = ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent

/** Only supplied operations are capabilities; [VectorDispatch] routes other shapes to portable scalar kernels. */
private object SimdVectorLeaves : VectorKernels {
    override val id: String = "jvm-simd"
    override val implementations = setOf(Dot, Nrm2, Iamax, Asum, Axpy, Scale, Swap, Rot)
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
    ): Double = SimdVectorOps.dot(a, aOff, b, bOff, len)

    override fun asum(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Double = SimdVectorOps.asum(v, vOff, len)

    override fun iamax(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Int = SimdVectorOps.iamax(v, vOff, len)

    override fun nrm2(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Double {
        val squares = SimdVectorOps.sumOfSquares(v, vOff, len)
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
    ) = SimdVectorOps.axpy(y, yOff, alpha, x, xOff, len)

    override fun scale(v: DoubleArray, vOff: Int, alpha: Double, len: Int, vStride: Int) =
        SimdVectorOps.scale(v, vOff, alpha, len)

    override fun swap(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int, len: Int, aStride: Int, bStride: Int) =
        SimdVectorOps.swap(a, aOff, b, bOff, len)

    @Suppress("LongParameterList")
    override fun rot(
        x: DoubleArray,
        xOff: Int,
        y: DoubleArray,
        yOff: Int,
        len: Int,
        c: Double,
        s: Double,
        xStride: Int,
        yStride: Int,
    ) = SimdVectorOps.rot(x, xOff, y, yOff, len, c, s)
}

internal val simdKernels: KernelSet by lazy {
    KernelSet(SimdVectorLeaves, SimdPanelKernels, SimdProductKernels, SimdTriangularKernels)
}
