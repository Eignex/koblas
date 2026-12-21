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
        if (vStride == 1) {
            for (i in 0 until len) {
                val magnitude = abs(v[vOff + i])
                if (magnitude > bestAbs) {
                    bestAbs = magnitude
                    best = i
                }
            }
            return best
        }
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
        if (aStride == 1 && bStride == 1) {
            var s0 = 0.0
            var s1 = 0.0
            var s2 = 0.0
            var s3 = 0.0
            var i = 0
            if (aOff == 0 && bOff == 0) {
                while (i + 4 <= len) {
                    s0 += a[i] * b[i]
                    s1 += a[i + 1] * b[i + 1]
                    s2 += a[i + 2] * b[i + 2]
                    s3 += a[i + 3] * b[i + 3]
                    i += 4
                }
                while (i < len) {
                    s0 += a[i] * b[i]
                    i++
                }
            } else {
                while (i + 4 <= len) {
                    s0 += a[aOff + i] * b[bOff + i]
                    s1 += a[aOff + i + 1] * b[bOff + i + 1]
                    s2 += a[aOff + i + 2] * b[bOff + i + 2]
                    s3 += a[aOff + i + 3] * b[bOff + i + 3]
                    i += 4
                }
                while (i < len) {
                    s0 += a[aOff + i] * b[bOff + i]
                    i++
                }
            }
            return (s0 + s1) + (s2 + s3)
        }
        var s = 0.0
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
        if (vStride == 1) {
            var s0 = 0.0
            var s1 = 0.0
            var s2 = 0.0
            var s3 = 0.0
            var i = 0
            while (i + 4 <= len) {
                s0 += abs(v[vOff + i])
                s1 += abs(v[vOff + i + 1])
                s2 += abs(v[vOff + i + 2])
                s3 += abs(v[vOff + i + 3])
                i += 4
            }
            while (i < len) {
                s0 += abs(v[vOff + i])
                i++
            }
            return (s0 + s1) + (s2 + s3)
        }
        var s = 0.0
        var iv = vOff
        for (i in 0 until len) {
            s += abs(v[iv])
            iv += vStride
        }
        return s
    }

    override fun nrm2(v: DoubleArray, vOff: Int, len: Int, vStride: Int): Double {
        val squares = if (vStride == 1) {
            var s0 = 0.0
            var s1 = 0.0
            var s2 = 0.0
            var s3 = 0.0
            var i = 0
            while (i + 4 <= len) {
                val v0 = v[vOff + i]
                val v1 = v[vOff + i + 1]
                val v2 = v[vOff + i + 2]
                val v3 = v[vOff + i + 3]
                s0 += v0 * v0
                s1 += v1 * v1
                s2 += v2 * v2
                s3 += v3 * v3
                i += 4
            }
            while (i < len) {
                val value = v[vOff + i]
                s0 += value * value
                i++
            }
            (s0 + s1) + (s2 + s3)
        } else {
            var sum = 0.0
            var at = vOff
            for (i in 0 until len) {
                val value = v[at]
                sum += value * value
                at += vStride
            }
            sum
        }
        return normFromSquares(v, vOff, vStride, len, squares)
    }
}
