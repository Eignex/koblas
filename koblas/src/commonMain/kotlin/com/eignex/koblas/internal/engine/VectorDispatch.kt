@file:Suppress("LongParameterList") // Primitive BLAS windows are forwarded without allocating call descriptions.

package com.eignex.koblas.internal.engine

import com.eignex.koblas.internal.engine.EngineImplementation.*
import com.eignex.koblas.internal.host.HostBlas
import com.eignex.koblas.internal.kernels.VectorKernels
import com.eignex.koblas.internal.kernels.scalar.ScalarKernels

/** Dispatches Level 1 operations across owned SIMD, portable scalar, and optional host vector leaves. */
internal class VectorDispatch(
    override val name: String,
    private val leaf: VectorKernels,
    private val host: HostBlas? = null,
    private val tuning: EngineTuning? = null,
) : VectorKernels {
    override val implementations: Set<EngineImplementation> =
        EngineImplementation.entries.filterTo(mutableSetOf()) { it.vector }

    private val owned: Array<VectorKernels> = EngineImplementation.entries.map { operation ->
        if (operation in leaf.implementations) leaf else ScalarKernels
    }.toTypedArray()

    private val minimums = IntArray(owned.size) { i ->
        val operation = EngineImplementation.entries[i]
        maxOf(owned[i].minimumLength(operation), tuning?.simdMinimum(operation) ?: 0)
    }

    private val hostAdjacent = IntArray(owned.size) { hostMinimum(EngineImplementation.entries[it], true) }
    private val hostStrided = IntArray(owned.size) { hostMinimum(EngineImplementation.entries[it], false) }
    private val hostMaximums = IntArray(owned.size) {
        tuning?.hostMaximum(EngineImplementation.entries[it]) ?: Int.MAX_VALUE
    }

    private fun hostMinimum(operation: EngineImplementation, contiguous: Boolean): Int =
        if (host == null || operation !in host.implementations) {
            -1
        } else {
            tuning?.hostMinimum(operation, contiguous) ?: 0
        }

    fun providerFor(operation: EngineImplementation, length: Int, contiguous: Boolean): VectorKernels {
        val i = operation.ordinal
        val limit = (if (contiguous) hostAdjacent else hostStrided)[i]
        if (limit >= 0 && length >= limit && length <= hostMaximums[i]) return requireNotNull(host)
        val candidate = owned[i]
        return if (length >= minimums[i] && (contiguous || !candidate.requiresUnitStride(operation))) {
            candidate
        } else {
            ScalarKernels
        }
    }

    /** A constant scalar receiver keeps short portable calls inlineable. */
    private inline fun <R> withVector(
        operation: EngineImplementation,
        length: Int,
        contiguous: Boolean = true,
        action: (VectorKernels) -> R,
    ): R {
        val provider = providerFor(operation, length, contiguous)
        return if (provider === ScalarKernels) action(ScalarKernels) else action(provider)
    }

    override fun dot(
        a: DoubleArray,
        aOff: Int,
        b: DoubleArray,
        bOff: Int,
        len: Int,
        aStride: Int,
        bStride: Int,
    ): Double = withVector(Dot, len, aStride == 1 && bStride == 1) {
        it.dot(a, aOff, b, bOff, len, aStride, bStride)
    }

    override fun sum(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Double =
        withVector(Sum, len, vStride == 1) { it.sum(v, vOff, len, vStride) }

    override fun nrm2(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Double =
        withVector(Nrm2, len, vStride == 1) { it.nrm2(v, vOff, len, vStride) }

    override fun asum(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Double =
        withVector(Asum, len, vStride == 1) { it.asum(v, vOff, len, vStride) }

    override fun iamax(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Int =
        withVector(Iamax, len, vStride == 1) { it.iamax(v, vOff, len, vStride) }

    override fun axpy(
        y: DoubleArray,
        yOff: Int,
        alpha: Double,
        x: DoubleArray,
        xOff: Int,
        len: Int,
        yStride: Int,
        xStride: Int,
    ) = withVector(Axpy, len, yStride == 1 && xStride == 1) {
        it.axpy(y, yOff, alpha, x, xOff, len, yStride, xStride)
    }

    override fun scale(v: DoubleArray, vOff: Int, alpha: Double, len: Int, vStride: Int) =
        withVector(Scale, len, vStride == 1) { it.scale(v, vOff, alpha, len, vStride) }

    override fun swap(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int, len: Int, aStride: Int, bStride: Int) =
        withVector(Swap, len, aStride == 1 && bStride == 1) {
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
    ) = withVector(Rot, len, xStride == 1 && yStride == 1) {
        it.rot(x, xOff, y, yOff, len, c, s, xStride, yStride)
    }

    override fun copy(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int, len: Int, aStride: Int, bStride: Int) =
        withVector(Copy, len, aStride == 1 && bStride == 1) {
            it.copy(a, aOff, b, bOff, len, aStride, bStride)
        }
}
