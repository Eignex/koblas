@file:Suppress("LongParameterList") // Primitive BLAS windows are forwarded without allocating call descriptions.

package com.eignex.koblas.internal.engine

import com.eignex.koblas.internal.engine.EngineImplementation.*
import com.eignex.koblas.internal.host.HostBlas
import com.eignex.koblas.internal.kernels.VectorKernels
import com.eignex.koblas.internal.kernels.scalar.ScalarVectorKernels

/** Dispatches Level 1 operations across owned SIMD, portable scalar, and optional host vector leaves. */
internal class VectorDispatch(
    override val name: String,
    private val leaf: VectorKernels,
    private val host: HostBlas? = null,
    tuning: EngineTuning? = null,
) : VectorKernels {
    override val implementations: Set<EngineImplementation> = ScalarVectorKernels.implementations

    private val ownedAdjacentMin = IntArray(EngineImplementation.VECTOR_COUNT) { i ->
        val op = EngineImplementation.entries[i]
        if (leaf !== ScalarVectorKernels && op in leaf.implementations) {
            val tuned = tuning?.simdMinimum(op) ?: 0
            if (tuned < 0) -1 else maxOf(leaf.minimumLength(op), tuned)
        } else {
            -1
        }
    }

    private val ownedStridedMin = IntArray(EngineImplementation.VECTOR_COUNT) { i ->
        val op = EngineImplementation.entries[i]
        if (ownedAdjacentMin[i] >= 0 && !leaf.requiresUnitStride(op)) ownedAdjacentMin[i] else -1
    }

    private val hostAdjacent: IntArray? = host?.let { h ->
        IntArray(EngineImplementation.VECTOR_COUNT) { i ->
            val op = EngineImplementation.entries[i]
            if (op in h.implementations) tuning?.hostMinimum(op, true) ?: 0 else -1
        }
    }

    private val hostStrided: IntArray? = host?.let { h ->
        IntArray(EngineImplementation.VECTOR_COUNT) { i ->
            val op = EngineImplementation.entries[i]
            if (op in h.implementations) tuning?.hostMinimum(op, false) ?: 0 else -1
        }
    }

    private val hostMaximums: IntArray? = host?.let {
        IntArray(EngineImplementation.VECTOR_COUNT) { i ->
            tuning?.hostMaximum(EngineImplementation.entries[i]) ?: Int.MAX_VALUE
        }
    }

    // Final per-operation contiguous thresholds let C2 fold owned-engine dispatch without array loads.
    private val dotMin: Int = ownedAdjacentMin[Dot.ordinal]
    private val nrm2Min: Int = ownedAdjacentMin[Nrm2.ordinal]
    private val asumMin: Int = ownedAdjacentMin[Asum.ordinal]
    private val iamaxMin: Int = ownedAdjacentMin[Iamax.ordinal]
    private val axpyMin: Int = ownedAdjacentMin[Axpy.ordinal]
    private val scaleMin: Int = ownedAdjacentMin[Scale.ordinal]
    private val swapMin: Int = ownedAdjacentMin[Swap.ordinal]
    private val rotMin: Int = ownedAdjacentMin[Rot.ordinal]
    private val copyMin: Int = ownedAdjacentMin[Copy.ordinal]

    fun providerFor(operation: EngineImplementation, length: Int, contiguous: Boolean): VectorKernels {
        val i = operation.ordinal
        val h = host
        if (h != null) {
            val limit = (if (contiguous) hostAdjacent!! else hostStrided!!)[i]
            if (limit >= 0 && length >= limit && length <= hostMaximums!![i]) return h
        }
        val min = (if (contiguous) ownedAdjacentMin else ownedStridedMin)[i]
        return if (min >= 0 && length >= min) leaf else ScalarVectorKernels
    }

    /** A constant scalar receiver keeps short portable calls inlineable. */
    private inline fun <R> withVector(
        operation: EngineImplementation,
        ownedMin: Int,
        length: Int,
        contiguous: Boolean = true,
        action: (VectorKernels) -> R,
    ): R {
        if (host == null && contiguous) {
            return if (ownedMin >= 0 && length >= ownedMin) action(leaf) else action(ScalarVectorKernels)
        }
        val provider = providerFor(operation, length, contiguous)
        return if (provider === ScalarVectorKernels) action(ScalarVectorKernels) else action(provider)
    }

    override fun dot(
        a: DoubleArray,
        aOff: Int,
        b: DoubleArray,
        bOff: Int,
        len: Int,
        aStride: Int,
        bStride: Int,
    ): Double = withVector(Dot, dotMin, len, aStride == 1 && bStride == 1) {
        it.dot(a, aOff, b, bOff, len, aStride, bStride)
    }

    override fun nrm2(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Double =
        withVector(Nrm2, nrm2Min, len, vStride == 1) { it.nrm2(v, vOff, len, vStride) }

    override fun asum(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Double =
        withVector(Asum, asumMin, len, vStride == 1) { it.asum(v, vOff, len, vStride) }

    override fun iamax(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Int =
        withVector(Iamax, iamaxMin, len, vStride == 1) { it.iamax(v, vOff, len, vStride) }

    override fun axpy(
        y: DoubleArray,
        yOff: Int,
        alpha: Double,
        x: DoubleArray,
        xOff: Int,
        len: Int,
        yStride: Int,
        xStride: Int,
    ) = withVector(Axpy, axpyMin, len, yStride == 1 && xStride == 1) {
        it.axpy(y, yOff, alpha, x, xOff, len, yStride, xStride)
    }

    override fun scale(v: DoubleArray, vOff: Int, alpha: Double, len: Int, vStride: Int) =
        withVector(Scale, scaleMin, len, vStride == 1) { it.scale(v, vOff, alpha, len, vStride) }

    override fun swap(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int, len: Int, aStride: Int, bStride: Int) =
        withVector(Swap, swapMin, len, aStride == 1 && bStride == 1) {
            it.swap(a, aOff, b, bOff, len, aStride, bStride)
        }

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
    ) = withVector(Rot, rotMin, len, xStride == 1 && yStride == 1) {
        it.rot(x, xOff, y, yOff, len, c, s, xStride, yStride)
    }

    override fun copy(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int, len: Int, aStride: Int, bStride: Int) =
        withVector(Copy, copyMin, len, aStride == 1 && bStride == 1) {
            it.copy(a, aOff, b, bOff, len, aStride, bStride)
        }
}
