@file:Suppress("LongParameterList") // Panels address independent array windows.

package com.eignex.koblas.internal.jvm25.simd

import com.eignex.koblas.internal.kernels.scalar.panelStore
import jdk.incubator.vector.DoubleVector
import jdk.incubator.vector.VectorOperators

private val SPECIES = SIMD_SPECIES
private val LANE = SPECIES.length()

/**
 * Eight columns per pass over the shared vector, which halves its reloads against four and gives every
 * column a chain of its own: eight chains cover the FMA latency without pairing.
 */
internal fun dotEight(
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    x: DoubleArray,
    xOffset: Int,
    rows: Int,
    beta: Double,
    y: DoubleArray,
    yOffset: Int,
    yStride: Int,
) {
    var v0 = DoubleVector.zero(SPECIES)
    var v1 = DoubleVector.zero(SPECIES)
    var v2 = DoubleVector.zero(SPECIES)
    var v3 = DoubleVector.zero(SPECIES)
    var v4 = DoubleVector.zero(SPECIES)
    var v5 = DoubleVector.zero(SPECIES)
    var v6 = DoubleVector.zero(SPECIES)
    var v7 = DoubleVector.zero(SPECIES)
    val a1 = aOffset + lda
    val a2 = a1 + lda
    val a3 = a2 + lda
    val a4 = a3 + lda
    val a5 = a4 + lda
    val a6 = a5 + lda
    val a7 = a6 + lda
    var i = 0
    val bound = SPECIES.loopBound(rows)
    while (i < bound) {
        val xv = DoubleVector.fromArray(SPECIES, x, xOffset + i)
        v0 = multiplyAdd(DoubleVector.fromArray(SPECIES, a, aOffset + i), xv, v0)
        v1 = multiplyAdd(DoubleVector.fromArray(SPECIES, a, a1 + i), xv, v1)
        v2 = multiplyAdd(DoubleVector.fromArray(SPECIES, a, a2 + i), xv, v2)
        v3 = multiplyAdd(DoubleVector.fromArray(SPECIES, a, a3 + i), xv, v3)
        v4 = multiplyAdd(DoubleVector.fromArray(SPECIES, a, a4 + i), xv, v4)
        v5 = multiplyAdd(DoubleVector.fromArray(SPECIES, a, a5 + i), xv, v5)
        v6 = multiplyAdd(DoubleVector.fromArray(SPECIES, a, a6 + i), xv, v6)
        v7 = multiplyAdd(DoubleVector.fromArray(SPECIES, a, a7 + i), xv, v7)
        i += LANE
    }
    var s0 = v0.reduceLanes(VectorOperators.ADD)
    var s1 = v1.reduceLanes(VectorOperators.ADD)
    var s2 = v2.reduceLanes(VectorOperators.ADD)
    var s3 = v3.reduceLanes(VectorOperators.ADD)
    var s4 = v4.reduceLanes(VectorOperators.ADD)
    var s5 = v5.reduceLanes(VectorOperators.ADD)
    var s6 = v6.reduceLanes(VectorOperators.ADD)
    var s7 = v7.reduceLanes(VectorOperators.ADD)
    while (i < rows) {
        val xi = x[xOffset + i]
        s0 += a[aOffset + i] * xi
        s1 += a[a1 + i] * xi
        s2 += a[a2 + i] * xi
        s3 += a[a3 + i] * xi
        s4 += a[a4 + i] * xi
        s5 += a[a5 + i] * xi
        s6 += a[a6 + i] * xi
        s7 += a[a7 + i] * xi
        i++
    }
    panelStore(y, yOffset, alpha, s0, beta)
    panelStore(y, yOffset + yStride, alpha, s1, beta)
    panelStore(y, yOffset + 2 * yStride, alpha, s2, beta)
    panelStore(y, yOffset + 3 * yStride, alpha, s3, beta)
    panelStore(y, yOffset + 4 * yStride, alpha, s4, beta)
    panelStore(y, yOffset + 5 * yStride, alpha, s5, beta)
    panelStore(y, yOffset + 6 * yStride, alpha, s6, beta)
    panelStore(y, yOffset + 7 * yStride, alpha, s7, beta)
}

/**
 * Four columns per pass over the shared vector, one chain each. [lda] and [yStride] may be negative,
 * which is how a triangular group walks its lines from the far end.
 */
internal fun dotFour(
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    x: DoubleArray,
    xOffset: Int,
    rows: Int,
    beta: Double,
    y: DoubleArray,
    yOffset: Int,
    yStride: Int,
) {
    var v0 = DoubleVector.zero(SPECIES)
    var v1 = DoubleVector.zero(SPECIES)
    var v2 = DoubleVector.zero(SPECIES)
    var v3 = DoubleVector.zero(SPECIES)
    val a1 = aOffset + lda
    val a2 = a1 + lda
    val a3 = a2 + lda
    var i = 0
    val bound = SPECIES.loopBound(rows)
    while (i < bound) {
        val xv = DoubleVector.fromArray(SPECIES, x, xOffset + i)
        v0 = multiplyAdd(DoubleVector.fromArray(SPECIES, a, aOffset + i), xv, v0)
        v1 = multiplyAdd(DoubleVector.fromArray(SPECIES, a, a1 + i), xv, v1)
        v2 = multiplyAdd(DoubleVector.fromArray(SPECIES, a, a2 + i), xv, v2)
        v3 = multiplyAdd(DoubleVector.fromArray(SPECIES, a, a3 + i), xv, v3)
        i += LANE
    }
    // A run shorter than a lane block, common in a triangular group, skips four empty reductions.
    val vectored = i > 0
    var s0 = if (vectored) v0.reduceLanes(VectorOperators.ADD) else 0.0
    var s1 = if (vectored) v1.reduceLanes(VectorOperators.ADD) else 0.0
    var s2 = if (vectored) v2.reduceLanes(VectorOperators.ADD) else 0.0
    var s3 = if (vectored) v3.reduceLanes(VectorOperators.ADD) else 0.0
    while (i < rows) {
        val xi = x[xOffset + i]
        s0 += a[aOffset + i] * xi
        s1 += a[a1 + i] * xi
        s2 += a[a2 + i] * xi
        s3 += a[a3 + i] * xi
        i++
    }
    panelStore(y, yOffset, alpha, s0, beta)
    panelStore(y, yOffset + yStride, alpha, s1, beta)
    panelStore(y, yOffset + 2 * yStride, alpha, s2, beta)
    panelStore(y, yOffset + 3 * yStride, alpha, s3, beta)
}

internal fun dotTwo(
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    x: DoubleArray,
    xOffset: Int,
    rows: Int,
    beta: Double,
    y: DoubleArray,
    yOffset: Int,
    yStride: Int,
) {
    var v0 = DoubleVector.zero(SPECIES)
    var v1 = DoubleVector.zero(SPECIES)
    var v0b = DoubleVector.zero(SPECIES)
    var v1b = DoubleVector.zero(SPECIES)
    val a1 = aOffset + lda
    var i = 0
    val bound = SPECIES.loopBound(rows)
    val pairBound = rows - rows % (2 * LANE)
    while (i < pairBound) {
        val xv0 = DoubleVector.fromArray(SPECIES, x, xOffset + i)
        v0 = multiplyAdd(DoubleVector.fromArray(SPECIES, a, aOffset + i), xv0, v0)
        v1 = multiplyAdd(DoubleVector.fromArray(SPECIES, a, a1 + i), xv0, v1)
        val xv1 = DoubleVector.fromArray(SPECIES, x, xOffset + i + LANE)
        v0b = multiplyAdd(DoubleVector.fromArray(SPECIES, a, aOffset + i + LANE), xv1, v0b)
        v1b = multiplyAdd(DoubleVector.fromArray(SPECIES, a, a1 + i + LANE), xv1, v1b)
        i += 2 * LANE
    }
    while (i < bound) {
        val xv = DoubleVector.fromArray(SPECIES, x, xOffset + i)
        v0 = multiplyAdd(DoubleVector.fromArray(SPECIES, a, aOffset + i), xv, v0)
        v1 = multiplyAdd(DoubleVector.fromArray(SPECIES, a, a1 + i), xv, v1)
        i += LANE
    }
    var s0 = v0.add(v0b).reduceLanes(VectorOperators.ADD)
    var s1 = v1.add(v1b).reduceLanes(VectorOperators.ADD)
    while (i < rows) {
        val xi = x[xOffset + i]
        s0 += a[aOffset + i] * xi
        s1 += a[a1 + i] * xi
        i++
    }
    panelStore(y, yOffset, alpha, s0, beta)
    panelStore(y, yOffset + yStride, alpha, s1, beta)
}

/**
 * Short [SimdPanelKernels.multiDot] panels run along one row or reduce a few rows with shared x registers.
 * Masked lane blocks would stay inside the window, but their masks allocate on the measured runtime.
 */
internal fun multiDotShort(
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    x: DoubleArray,
    xOffset: Int,
    rows: Int,
    columns: Int,
    beta: Double,
    y: DoubleArray,
    yOffset: Int,
    yStride: Int,
) {
    if (rows == 1) {
        scaledRow(alpha * x[xOffset], a, aOffset, lda, columns, beta, y, yOffset, yStride)
        return
    }
    // The first rows' x stays in registers across every column, and a column's products sum as a tree so
    // neighbouring columns overlap; reloading x and chaining the sum per column made a wide panel of a
    // few rows several times slower than the vendors.
    val x0 = x[xOffset]
    val x1 = x[xOffset + 1]
    if (rows >= 4) {
        val x2 = x[xOffset + 2]
        val x3 = x[xOffset + 3]
        for (c in 0 until columns) {
            val at = aOffset + c * lda
            var sum = (a[at] * x0 + a[at + 1] * x1) + (a[at + 2] * x2 + a[at + 3] * x3)
            for (i in 4 until rows) sum += a[at + i] * x[xOffset + i]
            panelStore(y, yOffset + c * yStride, alpha, sum, beta)
        }
        return
    }
    for (c in 0 until columns) {
        val at = aOffset + c * lda
        var sum = a[at] * x0 + a[at + 1] * x1
        if (rows == 3) sum += a[at + 2] * x[xOffset + 2]
        panelStore(y, yOffset + c * yStride, alpha, sum, beta)
    }
}

/** `y(c) = t · a(0, c) + beta · y(c)` along one stored row. */
internal fun scaledRow(
    t: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    columns: Int,
    beta: Double,
    y: DoubleArray,
    yOffset: Int,
    yStride: Int,
) {
    var c = 0
    if (lda == 1 && yStride == 1) {
        val tv = DoubleVector.broadcast(SPECIES, t)
        val bound = SPECIES.loopBound(columns)
        when (beta) {
            0.0 -> while (c < bound) {
                DoubleVector.fromArray(SPECIES, a, aOffset + c).mul(tv).intoArray(y, yOffset + c)
                c += LANE
            }

            1.0 -> while (c < bound) {
                multiplyAdd(
                    DoubleVector.fromArray(SPECIES, a, aOffset + c),
                    tv,
                    DoubleVector.fromArray(SPECIES, y, yOffset + c),
                ).intoArray(y, yOffset + c)
                c += LANE
            }

            else -> {
                val bv = DoubleVector.broadcast(SPECIES, beta)
                while (c < bound) {
                    multiplyAdd(
                        DoubleVector.fromArray(SPECIES, a, aOffset + c),
                        tv,
                        DoubleVector.fromArray(SPECIES, y, yOffset + c).mul(bv),
                    ).intoArray(y, yOffset + c)
                    c += LANE
                }
            }
        }
    }
    while (c < columns) {
        panelStore(y, yOffset + c * yStride, 1.0, t * a[aOffset + c * lda], beta)
        c++
    }
}
