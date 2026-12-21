@file:Suppress("LongParameterList") // Primitive windows carry arrays, offsets, strides and extents.

package com.eignex.koblas.internal.kernels.scalar

import com.eignex.koblas.internal.engine.EngineImplementation
import com.eignex.koblas.internal.kernels.VectorKernels
import kotlin.math.abs

/** Portable arithmetic for strided vector windows. */
internal object ScalarVectorKernels : VectorKernels {
    override val name: String = "scalar"
    override val id: String = "portable"
    override val implementations: Set<EngineImplementation> =
        EngineImplementation.entries.filterTo(mutableSetOf()) { it.vector }

    /** First index of the largest magnitude in the run, ignoring NaNs and retaining the first tie. */
    override fun iamax(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Int {
        if (len == 0) return -1
        var best = 0
        var bestAbs = 0.0
        var iv = vOff
        for (i in 0 until len) {
            val magnitude = abs(v[iv])
            if (magnitude > bestAbs) {
                bestAbs = magnitude
                best = i
            }
            iv += vStride
        }
        return best
    }

    /** `a · b` over [len] elements of each run. */
    override fun dot(
        a: DoubleArray,
        aOff: Int,
        b: DoubleArray,
        bOff: Int,
        len: Int,
        aStride: Int,
        bStride: Int,
    ): Double {
        var s = 0.0
        if (aStride == 1 && bStride == 1) {
            if (aOff == 0 && bOff == 0) {
                for (i in 0 until len) s += a[i] * b[i]
            } else {
                for (i in 0 until len) s += a[aOff + i] * b[bOff + i]
            }
            return s
        }
        var ia = aOff
        var ib = bOff
        for (i in 0 until len) {
            s += a[ia] * b[ib]
            ia += aStride
            ib += bStride
        }
        return s
    }

    /** Exchange the two runs over [len] elements. */
    override fun swap(
        a: DoubleArray,
        aOff: Int,
        b: DoubleArray,
        bOff: Int,
        len: Int,
        aStride: Int,
        bStride: Int,
    ) {
        if (aStride == 1 && bStride == 1) {
            for (i in 0 until len) {
                val t = a[aOff + i]
                a[aOff + i] = b[bOff + i]
                b[bOff + i] = t
            }
            return
        }
        var ia = aOff
        var ib = bOff
        for (i in 0 until len) {
            val t = a[ia]
            a[ia] = b[ib]
            b[ib] = t
            ia += aStride
            ib += bStride
        }
    }

    /** `y += alpha * x` over [len] elements. A zero [alpha] leaves y alone rather than adding zeroes. */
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
        if (alpha == 0.0) return
        if (yStride == 1 && xStride == 1) {
            for (i in 0 until len) y[yOff + i] += alpha * x[xOff + i]
            return
        }
        var iy = yOff
        var ix = xOff
        for (i in 0 until len) {
            y[iy] += alpha * x[ix]
            iy += yStride
            ix += xStride
        }
    }

    /** `v *= alpha` over [len] elements. A unit [alpha] leaves v alone. */
    override fun scale(v: DoubleArray, vOff: Int, alpha: Double, len: Int, vStride: Int) {
        if (alpha == 1.0) return
        if (vStride == 1) {
            for (i in 0 until len) v[vOff + i] *= alpha
            return
        }
        var iv = vOff
        for (i in 0 until len) {
            v[iv] *= alpha
            iv += vStride
        }
    }

    /** Apply the plane rotation `(c, s, -s, c)` to [len] elements of each run, loading each pair before storing. */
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
    ) {
        if (xStride == 1 && yStride == 1) {
            for (i in 0 until len) {
                val xi = x[xOff + i]
                val yi = y[yOff + i]
                x[xOff + i] = c * xi + s * yi
                y[yOff + i] = c * yi - s * xi
            }
        } else {
            var ix = xOff
            var iy = yOff
            for (i in 0 until len) {
                val a = x[ix]
                val b = y[iy]
                x[ix] = c * a + s * b
                y[iy] = c * b - s * a
                ix += xStride
                iy += yStride
            }
        }
    }

    /** Copy a vector window, preserving its logical strides. */
    override fun copy(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int, len: Int, aStride: Int, bStride: Int) {
        if (aStride == 1 && bStride == 1) {
            a.copyInto(b, bOff, aOff, aOff + len)
        } else {
            var ia = aOff
            var ib = bOff
            for (i in 0 until len) {
                b[ib] = a[ia]
                ia += aStride
                ib += bStride
            }
        }
    }

    /** Sum of absolute values over the strided run (BLAS `dasum`). */
    override fun asum(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Double {
        var s = 0.0
        if (vStride == 1) {
            for (i in 0 until len) s += abs(v[vOff + i])
            return s
        }
        var iv = vOff
        for (i in 0 until len) {
            s += abs(v[iv])
            iv += vStride
        }
        return s
    }

    override fun nrm2(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Double {
        var squares = 0.0
        if (vStride == 1) {
            for (i in 0 until len) {
                val value = v[vOff + i]
                squares += value * value
            }
        } else {
            var at = vOff
            for (i in 0 until len) {
                val value = v[at]
                squares += value * value
                at += vStride
            }
        }
        return normFromSquares(v, vOff, vStride, len, squares)
    }
}
