@file:Suppress("LongParameterList")

package com.eignex.koblas.internal.kernels.scalar

import com.eignex.koblas.internal.kernels.PanelKernels
import com.eignex.koblas.internal.kernels.PanelWork

internal object ScalarPanelKernels : PanelKernels {
    override val name: String = "scalar"
    override val id: String = "portable"

    /** Share each vector load across four dot, update, or coupled columns, or two rank columns. */
    override fun executionGroup(work: PanelWork, rows: Int, columns: Int, contiguous: Boolean): Int {
        val preferred = when (work) {
            PanelWork.RankUpdate -> PANEL_NARROW_GROUP
            PanelWork.MultiDot, PanelWork.ColumnUpdate, PanelWork.CoupledDotUpdate -> PANEL_WIDE_GROUP
        }
        return if (columns <= 0) 1 else minOf(preferred, columns)
    }

    override fun multiDot(
        alpha: Double,
        a: DoubleArray,
        aOffset: Int,
        lda: Int,
        x: DoubleArray,
        xOffset: Int,
        xStride: Int,
        rows: Int,
        columns: Int,
        beta: Double,
        y: DoubleArray,
        yOffset: Int,
        yStride: Int,
    ) {
        var c = 0
        while (c + PANEL_WIDE_GROUP <= columns) {
            val to = yOffset + c * yStride
            panelDotFour(a, aOffset + c * lda, lda, x, xOffset, xStride, rows, alpha, beta, y, to, yStride)
            c += PANEL_WIDE_GROUP
        }
        while (c < columns) {
            val sum = panelDotOne(a, aOffset + c * lda, x, xOffset, xStride, rows)
            panelStore(y, yOffset + c * yStride, alpha, sum, beta)
            c++
        }
    }

    private fun panelDotFour(
        a: DoubleArray,
        aOffset: Int,
        lda: Int,
        x: DoubleArray,
        xOffset: Int,
        xStride: Int,
        rows: Int,
        alpha: Double,
        beta: Double,
        y: DoubleArray,
        yOffset: Int,
        yStride: Int,
    ) {
        var s0 = 0.0
        var s1 = 0.0
        var s2 = 0.0
        var s3 = 0.0
        val a1 = aOffset + lda
        val a2 = a1 + lda
        val a3 = a2 + lda
        if (xStride == 1) {
            for (i in 0 until rows) {
                val v = x[xOffset + i]
                s0 += a[aOffset + i] * v
                s1 += a[a1 + i] * v
                s2 += a[a2 + i] * v
                s3 += a[a3 + i] * v
            }
        } else {
            var at = xOffset
            for (i in 0 until rows) {
                val v = x[at]
                s0 += a[aOffset + i] * v
                s1 += a[a1 + i] * v
                s2 += a[a2 + i] * v
                s3 += a[a3 + i] * v
                at += xStride
            }
        }
        panelStore(y, yOffset, alpha, s0, beta)
        panelStore(y, yOffset + yStride, alpha, s1, beta)
        panelStore(y, yOffset + 2 * yStride, alpha, s2, beta)
        panelStore(y, yOffset + 3 * yStride, alpha, s3, beta)
    }

    private fun panelDotOne(
        a: DoubleArray,
        aOffset: Int,
        x: DoubleArray,
        xOffset: Int,
        xStride: Int,
        rows: Int,
    ): Double {
        if (xStride == 1) {
            var s0 = 0.0
            var s1 = 0.0
            var s2 = 0.0
            var s3 = 0.0
            var i = 0
            while (i + 4 <= rows) {
                s0 += a[aOffset + i] * x[xOffset + i]
                s1 += a[aOffset + i + 1] * x[xOffset + i + 1]
                s2 += a[aOffset + i + 2] * x[xOffset + i + 2]
                s3 += a[aOffset + i + 3] * x[xOffset + i + 3]
                i += 4
            }
            while (i < rows) {
                s0 += a[aOffset + i] * x[xOffset + i]
                i++
            }
            return (s0 + s1) + (s2 + s3)
        }
        var sum = 0.0
        var at = xOffset
        for (i in 0 until rows) {
            sum += a[aOffset + i] * x[at]
            at += xStride
        }
        return sum
    }

    override fun columnUpdate(
        alpha: Double,
        a: DoubleArray,
        aOffset: Int,
        lda: Int,
        x: DoubleArray,
        xOffset: Int,
        xStride: Int,
        rows: Int,
        columns: Int,
        y: DoubleArray,
        yOffset: Int,
        yStride: Int,
    ) {
        if (rows <= 0 || columns <= 0) return
        if (yStride == 1) {
            columnUpdateUnit(alpha, a, aOffset, lda, x, xOffset, xStride, rows, columns, y, yOffset)
        } else {
            columnUpdateStrided(alpha, a, aOffset, lda, x, xOffset, xStride, rows, columns, y, yOffset, yStride)
        }
    }

    private fun columnUpdateUnit(
        alpha: Double,
        a: DoubleArray,
        aOffset: Int,
        lda: Int,
        x: DoubleArray,
        xOffset: Int,
        xStride: Int,
        rows: Int,
        columns: Int,
        y: DoubleArray,
        yOffset: Int,
    ) {
        var c = 0
        while (c + PANEL_WIDE_GROUP <= columns) {
            val t0 = alpha * x[xOffset + c * xStride]
            val t1 = alpha * x[xOffset + (c + 1) * xStride]
            val t2 = alpha * x[xOffset + (c + 2) * xStride]
            val t3 = alpha * x[xOffset + (c + 3) * xStride]
            val a0 = aOffset + c * lda
            val a1 = a0 + lda
            val a2 = a1 + lda
            val a3 = a2 + lda
            for (i in 0 until rows) {
                y[yOffset + i] += t0 * a[a0 + i] + t1 * a[a1 + i] + t2 * a[a2 + i] + t3 * a[a3 + i]
            }
            c += PANEL_WIDE_GROUP
        }
        while (c < columns) {
            val t = alpha * x[xOffset + c * xStride]
            val at = aOffset + c * lda
            for (i in 0 until rows) y[yOffset + i] += t * a[at + i]
            c++
        }
    }

    private fun columnUpdateStrided(
        alpha: Double,
        a: DoubleArray,
        aOffset: Int,
        lda: Int,
        x: DoubleArray,
        xOffset: Int,
        xStride: Int,
        rows: Int,
        columns: Int,
        y: DoubleArray,
        yOffset: Int,
        yStride: Int,
    ) {
        var c = 0
        while (c + PANEL_WIDE_GROUP <= columns) {
            val t0 = alpha * x[xOffset + c * xStride]
            val t1 = alpha * x[xOffset + (c + 1) * xStride]
            val t2 = alpha * x[xOffset + (c + 2) * xStride]
            val t3 = alpha * x[xOffset + (c + 3) * xStride]
            val a0 = aOffset + c * lda
            val a1 = a0 + lda
            val a2 = a1 + lda
            val a3 = a2 + lda
            var to = yOffset
            for (i in 0 until rows) {
                y[to] += t0 * a[a0 + i] + t1 * a[a1 + i] + t2 * a[a2 + i] + t3 * a[a3 + i]
                to += yStride
            }
            c += PANEL_WIDE_GROUP
        }
        while (c < columns) {
            val t = alpha * x[xOffset + c * xStride]
            val at = aOffset + c * lda
            var to = yOffset
            for (i in 0 until rows) {
                y[to] += t * a[at + i]
                to += yStride
            }
            c++
        }
    }

    override fun coupledUpdateDot(
        alpha: Double,
        a: DoubleArray,
        aOffset: Int,
        lda: Int,
        x: DoubleArray,
        xOffset: Int,
        rows: Int,
        columns: Int,
        y: DoubleArray,
        yOffset: Int,
        coefficients: DoubleArray,
        coefficientOffset: Int,
        sums: DoubleArray,
        sumOffset: Int,
        xStride: Int,
        yStride: Int,
        coefficientStride: Int,
        sumStride: Int,
    ) {
        if (rows <= 0 || columns <= 0) return
        val unit = xStride == 1 && yStride == 1
        var c = 0
        while (c + PANEL_WIDE_GROUP <= columns) {
            val t0 = alpha * coefficients[coefficientOffset + c * coefficientStride]
            val t1 = alpha * coefficients[coefficientOffset + (c + 1) * coefficientStride]
            val t2 = alpha * coefficients[coefficientOffset + (c + 2) * coefficientStride]
            val t3 = alpha * coefficients[coefficientOffset + (c + 3) * coefficientStride]
            val a0 = aOffset + c * lda
            val a1 = a0 + lda
            val a2 = a1 + lda
            val a3 = a2 + lda
            var s0 = 0.0
            var s1 = 0.0
            var s2 = 0.0
            var s3 = 0.0
            if (unit) {
                for (i in 0 until rows) {
                    val v0 = a[a0 + i]
                    val v1 = a[a1 + i]
                    val v2 = a[a2 + i]
                    val v3 = a[a3 + i]
                    y[yOffset + i] += t0 * v0 + t1 * v1 + t2 * v2 + t3 * v3
                    val xv = x[xOffset + i]
                    s0 += v0 * xv
                    s1 += v1 * xv
                    s2 += v2 * xv
                    s3 += v3 * xv
                }
            } else {
                var yi = yOffset
                var xi = xOffset
                for (i in 0 until rows) {
                    val v0 = a[a0 + i]
                    val v1 = a[a1 + i]
                    val v2 = a[a2 + i]
                    val v3 = a[a3 + i]
                    y[yi] += t0 * v0 + t1 * v1 + t2 * v2 + t3 * v3
                    val xv = x[xi]
                    s0 += v0 * xv
                    s1 += v1 * xv
                    s2 += v2 * xv
                    s3 += v3 * xv
                    yi += yStride
                    xi += xStride
                }
            }
            sums[sumOffset + c * sumStride] += alpha * s0
            sums[sumOffset + (c + 1) * sumStride] += alpha * s1
            sums[sumOffset + (c + 2) * sumStride] += alpha * s2
            sums[sumOffset + (c + 3) * sumStride] += alpha * s3
            c += PANEL_WIDE_GROUP
        }
        while (c + PANEL_NARROW_GROUP <= columns) {
            val t0 = alpha * coefficients[coefficientOffset + c * coefficientStride]
            val t1 = alpha * coefficients[coefficientOffset + (c + 1) * coefficientStride]
            val a0 = aOffset + c * lda
            val a1 = a0 + lda
            var s0 = 0.0
            var s1 = 0.0
            if (unit) {
                for (i in 0 until rows) {
                    val v0 = a[a0 + i]
                    val v1 = a[a1 + i]
                    y[yOffset + i] += t0 * v0 + t1 * v1
                    val xv = x[xOffset + i]
                    s0 += v0 * xv
                    s1 += v1 * xv
                }
            } else {
                var yi = yOffset
                var xi = xOffset
                for (i in 0 until rows) {
                    val v0 = a[a0 + i]
                    val v1 = a[a1 + i]
                    y[yi] += t0 * v0 + t1 * v1
                    val xv = x[xi]
                    s0 += v0 * xv
                    s1 += v1 * xv
                    yi += yStride
                    xi += xStride
                }
            }
            sums[sumOffset + c * sumStride] += alpha * s0
            sums[sumOffset + (c + 1) * sumStride] += alpha * s1
            c += PANEL_NARROW_GROUP
        }
        while (c < columns) {
            val t = alpha * coefficients[coefficientOffset + c * coefficientStride]
            val at = aOffset + c * lda
            var sum = 0.0
            if (unit) {
                for (i in 0 until rows) {
                    val v = a[at + i]
                    y[yOffset + i] += t * v
                    sum += v * x[xOffset + i]
                }
            } else {
                var yi = yOffset
                var xi = xOffset
                for (i in 0 until rows) {
                    val v = a[at + i]
                    y[yi] += t * v
                    sum += v * x[xi]
                    yi += yStride
                    xi += xStride
                }
            }
            sums[sumOffset + c * sumStride] += alpha * sum
            c++
        }
    }

    override fun rankUpdate(
        alpha: Double,
        a: DoubleArray,
        aOffset: Int,
        lda: Int,
        x: DoubleArray,
        xOffset: Int,
        xStride: Int,
        rows: Int,
        columns: Int,
        coefficients: DoubleArray,
        coefficientOffset: Int,
        coefficientStride: Int,
    ) {
        if (rows <= 0 || columns <= 0) return
        if (xStride == 1) {
            rankUpdateUnit(
                alpha, a, aOffset, lda, x, xOffset, rows, columns,
                coefficients, coefficientOffset, coefficientStride,
            )
        } else {
            rankUpdateStrided(
                alpha, a, aOffset, lda, x, xOffset, xStride, rows, columns,
                coefficients, coefficientOffset, coefficientStride,
            )
        }
    }

    private fun rankUpdateUnit(
        alpha: Double,
        a: DoubleArray,
        aOffset: Int,
        lda: Int,
        x: DoubleArray,
        xOffset: Int,
        rows: Int,
        columns: Int,
        coefficients: DoubleArray,
        coefficientOffset: Int,
        coefficientStride: Int,
    ) {
        var c = 0
        while (c + PANEL_NARROW_GROUP <= columns) {
            val t0 = alpha * coefficients[coefficientOffset + c * coefficientStride]
            val t1 = alpha * coefficients[coefficientOffset + (c + 1) * coefficientStride]
            val a0 = aOffset + c * lda
            val a1 = a0 + lda
            for (i in 0 until rows) {
                val v = x[xOffset + i]
                a[a0 + i] += t0 * v
                a[a1 + i] += t1 * v
            }
            c += PANEL_NARROW_GROUP
        }
        while (c < columns) {
            val t = alpha * coefficients[coefficientOffset + c * coefficientStride]
            val at = aOffset + c * lda
            for (i in 0 until rows) a[at + i] += t * x[xOffset + i]
            c++
        }
    }

    private fun rankUpdateStrided(
        alpha: Double,
        a: DoubleArray,
        aOffset: Int,
        lda: Int,
        x: DoubleArray,
        xOffset: Int,
        xStride: Int,
        rows: Int,
        columns: Int,
        coefficients: DoubleArray,
        coefficientOffset: Int,
        coefficientStride: Int,
    ) {
        var c = 0
        while (c + PANEL_NARROW_GROUP <= columns) {
            val t0 = alpha * coefficients[coefficientOffset + c * coefficientStride]
            val t1 = alpha * coefficients[coefficientOffset + (c + 1) * coefficientStride]
            val a0 = aOffset + c * lda
            val a1 = a0 + lda
            var from = xOffset
            for (i in 0 until rows) {
                val v = x[from]
                a[a0 + i] += t0 * v
                a[a1 + i] += t1 * v
                from += xStride
            }
            c += PANEL_NARROW_GROUP
        }
        while (c < columns) {
            val t = alpha * coefficients[coefficientOffset + c * coefficientStride]
            val at = aOffset + c * lda
            var from = xOffset
            for (i in 0 until rows) {
                a[at + i] += t * x[from]
                from += xStride
            }
            c++
        }
    }

    override fun rankTwoUpdate(
        alpha: Double,
        a: DoubleArray,
        aOffset: Int,
        lda: Int,
        x: DoubleArray,
        xOffset: Int,
        xStride: Int,
        y: DoubleArray,
        yOffset: Int,
        yStride: Int,
        rows: Int,
        columns: Int,
        u: DoubleArray,
        uOffset: Int,
        uStride: Int,
        v: DoubleArray,
        vOffset: Int,
        vStride: Int,
    ) {
        if (rows <= 0 || columns <= 0) return
        val unit = xStride == 1 && yStride == 1
        var c = 0
        while (c + PANEL_NARROW_GROUP <= columns) {
            val s0 = alpha * u[uOffset + c * uStride]
            val t0 = alpha * v[vOffset + c * vStride]
            val s1 = alpha * u[uOffset + (c + 1) * uStride]
            val t1 = alpha * v[vOffset + (c + 1) * vStride]
            val a0 = aOffset + c * lda
            val a1 = a0 + lda
            if (unit) {
                for (i in 0 until rows) {
                    val xi = x[xOffset + i]
                    val yi = y[yOffset + i]
                    a[a0 + i] += s0 * xi + t0 * yi
                    a[a1 + i] += s1 * xi + t1 * yi
                }
            } else {
                var fromX = xOffset
                var fromY = yOffset
                for (i in 0 until rows) {
                    val xi = x[fromX]
                    val yi = y[fromY]
                    a[a0 + i] += s0 * xi + t0 * yi
                    a[a1 + i] += s1 * xi + t1 * yi
                    fromX += xStride
                    fromY += yStride
                }
            }
            c += PANEL_NARROW_GROUP
        }
        while (c < columns) {
            val s = alpha * u[uOffset + c * uStride]
            val t = alpha * v[vOffset + c * vStride]
            val at = aOffset + c * lda
            if (unit) {
                for (i in 0 until rows) a[at + i] += s * x[xOffset + i] + t * y[yOffset + i]
            } else {
                var fromX = xOffset
                var fromY = yOffset
                for (i in 0 until rows) {
                    a[at + i] += s * x[fromX] + t * y[fromY]
                    fromX += xStride
                    fromY += yStride
                }
            }
            c++
        }
    }
}

internal fun panelStore(y: DoubleArray, at: Int, alpha: Double, sum: Double, beta: Double) {
    y[at] = if (beta == 0.0) alpha * sum else alpha * sum + beta * y[at]
}

private const val PANEL_WIDE_GROUP = 4

private const val PANEL_NARROW_GROUP = 2
