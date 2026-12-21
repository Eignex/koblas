@file:Suppress("LongParameterList")

package com.eignex.koblas.internal.kernels

import com.eignex.koblas.internal.engine.EngineImplementation

internal interface VectorKernels {
    val name: String
    val id: String get() = name
    val implementations: Set<EngineImplementation> get() = emptySet()

    fun requiresUnitStride(implementation: EngineImplementation): Boolean = false

    fun minimumLength(implementation: EngineImplementation): Int = 0

    fun dot(
        a: DoubleArray,
        aOff: Int,
        b: DoubleArray,
        bOff: Int,
        len: Int,
        aStride: Int = 1,
        bStride: Int = 1,
    ): Double = missingKernel(name)

    /** Zero [alpha] must skip the products. */
    fun axpy(
        y: DoubleArray,
        yOff: Int,
        alpha: Double,
        x: DoubleArray,
        xOff: Int,
        len: Int,
        yStride: Int = 1,
        xStride: Int = 1,
    ): Unit = missingKernel(name)

    fun scale(v: DoubleArray, vOff: Int, alpha: Double, len: Int, vStride: Int = 1): Unit = missingKernel(name)

    /** Rescale to avoid overflow and underflow when squaring. */
    fun nrm2(v: DoubleArray, vOff: Int, len: Int, vStride: Int = 1): Double = missingKernel(name)

    fun asum(v: DoubleArray, vOff: Int, len: Int, vStride: Int = 1): Double = missingKernel(name)

    /** Return a logical index or -1 for an empty run. Ties and NaNs are implementation dependent. */
    fun iamax(v: DoubleArray, vOff: Int, len: Int, vStride: Int = 1): Int = missingKernel(name)

    /** Load both entries before storing either result so identical windows are safe. */
    @Suppress("LongParameterList")
    fun rot(
        x: DoubleArray,
        xOff: Int,
        y: DoubleArray,
        yOff: Int,
        len: Int,
        c: Double,
        s: Double,
        xStride: Int = 1,
        yStride: Int = 1,
    ): Unit = missingKernel(name)

    fun swap(
        a: DoubleArray,
        aOff: Int,
        b: DoubleArray,
        bOff: Int,
        len: Int,
        aStride: Int = 1,
        bStride: Int = 1,
    ): Unit = missingKernel(name)

    /** Callers stage destructive overlap before dispatch. */
    fun copy(
        a: DoubleArray,
        aOff: Int,
        b: DoubleArray,
        bOff: Int,
        len: Int,
        aStride: Int = 1,
        bStride: Int = 1,
    ): Unit = missingKernel(name)
}

private fun missingKernel(name: String): Nothing =
    throw UnsupportedOperationException("This operation is not supplied by $name")
