@file:Suppress("LongParameterList") // Panels address independent array windows.

package com.eignex.koblas.internal.jvm25.simd

import jdk.incubator.vector.DoubleVector

private val SPECIES = SIMD_SPECIES
private val LANE = SPECIES.length()

/** Small panel calls otherwise pay another JVM frame for every eight columns. */
@Suppress("NOTHING_TO_INLINE")
internal inline fun updateEight(
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    rows: Int,
    y: DoubleArray,
    yOffset: Int,
    t0: Double,
    t1: Double,
    t2: Double,
    t3: Double,
    t4: Double,
    t5: Double,
    t6: Double,
    t7: Double,
) {
    val c0 = DoubleVector.broadcast(SPECIES, t0)
    val c1 = DoubleVector.broadcast(SPECIES, t1)
    val c2 = DoubleVector.broadcast(SPECIES, t2)
    val c3 = DoubleVector.broadcast(SPECIES, t3)
    val c4 = DoubleVector.broadcast(SPECIES, t4)
    val c5 = DoubleVector.broadcast(SPECIES, t5)
    val c6 = DoubleVector.broadcast(SPECIES, t6)
    val c7 = DoubleVector.broadcast(SPECIES, t7)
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
        var acc0 = DoubleVector.fromArray(SPECIES, y, yOffset + i)
        acc0 = multiplyAdd(c0, DoubleVector.fromArray(SPECIES, a, aOffset + i), acc0)
        var acc1 = c1.mul(DoubleVector.fromArray(SPECIES, a, a1 + i))
        acc0 = multiplyAdd(c2, DoubleVector.fromArray(SPECIES, a, a2 + i), acc0)
        acc1 = multiplyAdd(c3, DoubleVector.fromArray(SPECIES, a, a3 + i), acc1)
        acc0 = multiplyAdd(c4, DoubleVector.fromArray(SPECIES, a, a4 + i), acc0)
        acc1 = multiplyAdd(c5, DoubleVector.fromArray(SPECIES, a, a5 + i), acc1)
        acc0 = multiplyAdd(c6, DoubleVector.fromArray(SPECIES, a, a6 + i), acc0)
        acc1 = multiplyAdd(c7, DoubleVector.fromArray(SPECIES, a, a7 + i), acc1)
        acc0.add(acc1).intoArray(y, yOffset + i)
        i += LANE
    }
    while (i < rows) {
        y[yOffset + i] += t0 * a[aOffset + i] +
            t1 * a[a1 + i] +
            t2 * a[a2 + i] +
            t3 * a[a3 + i] +
            t4 * a[a4 + i] +
            t5 * a[a5 + i] +
            t6 * a[a6 + i] +
            t7 * a[a7 + i]
        i++
    }
}

/** `y += t0 · a0 + … + t3 · a3` over four lines [lda] apart; [lda] may be negative, as [dotFour]'s may. */
internal fun updateFour(
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    rows: Int,
    y: DoubleArray,
    yOffset: Int,
    t0: Double,
    t1: Double,
    t2: Double,
    t3: Double,
) {
    val c0 = DoubleVector.broadcast(SPECIES, t0)
    val c1 = DoubleVector.broadcast(SPECIES, t1)
    val c2 = DoubleVector.broadcast(SPECIES, t2)
    val c3 = DoubleVector.broadcast(SPECIES, t3)
    val a1 = aOffset + lda
    val a2 = a1 + lda
    val a3 = a2 + lda
    var i = 0
    val bound = SPECIES.loopBound(rows)
    while (i < bound) {
        var acc0 = multiplyAdd(
            DoubleVector.fromArray(SPECIES, a, aOffset + i),
            c0,
            DoubleVector.fromArray(SPECIES, y, yOffset + i),
        )
        var acc1 = DoubleVector.fromArray(SPECIES, a, a1 + i).mul(c1)
        acc0 = multiplyAdd(DoubleVector.fromArray(SPECIES, a, a2 + i), c2, acc0)
        acc1 = multiplyAdd(DoubleVector.fromArray(SPECIES, a, a3 + i), c3, acc1)
        acc0.add(acc1).intoArray(y, yOffset + i)
        i += LANE
    }
    while (i < rows) {
        y[yOffset + i] += t0 * a[aOffset + i] + t1 * a[a1 + i] + t2 * a[a2 + i] + t3 * a[a3 + i]
        i++
    }
}

/** `y += t · a` over one contiguous run, shared by every single-column update and scatter. */
internal fun updateOne(a: DoubleArray, aOffset: Int, rows: Int, y: DoubleArray, yOffset: Int, t: Double) {
    val coefficient = DoubleVector.broadcast(SPECIES, t)
    var i = 0
    val bound = SPECIES.loopBound(rows)
    while (i < bound) {
        multiplyAdd(
            DoubleVector.fromArray(SPECIES, a, aOffset + i),
            coefficient,
            DoubleVector.fromArray(SPECIES, y, yOffset + i),
        ).intoArray(y, yOffset + i)
        i += LANE
    }
    while (i < rows) {
        y[yOffset + i] += t * a[aOffset + i]
        i++
    }
}

internal fun updateTwo(
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    rows: Int,
    y: DoubleArray,
    yOffset: Int,
    t0: Double,
    t1: Double,
) {
    val c0 = DoubleVector.broadcast(SPECIES, t0)
    val c1 = DoubleVector.broadcast(SPECIES, t1)
    val a1 = aOffset + lda
    var i = 0
    val bound = SPECIES.loopBound(rows)
    while (i < bound) {
        var acc = DoubleVector.fromArray(SPECIES, y, yOffset + i)
        acc = multiplyAdd(DoubleVector.fromArray(SPECIES, a, aOffset + i), c0, acc)
        acc = multiplyAdd(DoubleVector.fromArray(SPECIES, a, a1 + i), c1, acc)
        acc.intoArray(y, yOffset + i)
        i += LANE
    }
    while (i < rows) {
        y[yOffset + i] += t0 * a[aOffset + i] + t1 * a[a1 + i]
        i++
    }
}

/**
 * Short [SimdPanelKernels.columnUpdate] panels arrive whole from [SimdPanelKernels.executionGroup].
 * One row runs as a dot; more rows stay in scalar registers across every column, four or two at a time.
 */
internal fun columnUpdateShort(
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
    if (rows == 1) {
        val sum = if (lda == 1 && xStride == 1) {
            SimdVectorOps.dot(a, aOffset, x, xOffset, columns)
        } else {
            stridedDot(a, aOffset, lda, x, xOffset, xStride, columns)
        }
        y[yOffset] += alpha * sum
        return
    }
    var r = 0
    while (r + 4 <= rows) {
        shortQuad(alpha, a, aOffset + r, lda, x, xOffset, xStride, columns, y, yOffset + r)
        r += 4
    }
    if (r + 2 <= rows) {
        shortPair(alpha, a, aOffset + r, lda, x, xOffset, xStride, columns, y, yOffset + r)
        r += 2
    }
    if (r < rows) y[yOffset + r] += alpha * stridedDot(a, aOffset + r, lda, x, xOffset, xStride, columns)
}

/**
 * Four rows of a short column update in scalar registers across every column, two chains per row over
 * the even and the odd columns. Written back per column pair, the destination was a chain through
 * memory that left a wide panel of a few rows several times behind the vendors.
 */
internal fun shortQuad(
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    x: DoubleArray,
    xOffset: Int,
    xStride: Int,
    columns: Int,
    y: DoubleArray,
    yOffset: Int,
) {
    var e0 = 0.0
    var e1 = 0.0
    var e2 = 0.0
    var e3 = 0.0
    var o0 = 0.0
    var o1 = 0.0
    var o2 = 0.0
    var o3 = 0.0
    var c = 0
    var xi = xOffset
    var at = aOffset
    val xStep2 = 2 * xStride
    val aStep2 = 2 * lda
    while (c + 2 <= columns) {
        val t0 = x[xi]
        val t1 = x[xi + xStride]
        val bt = at + lda
        e0 += a[at] * t0
        e1 += a[at + 1] * t0
        e2 += a[at + 2] * t0
        e3 += a[at + 3] * t0
        o0 += a[bt] * t1
        o1 += a[bt + 1] * t1
        o2 += a[bt + 2] * t1
        o3 += a[bt + 3] * t1
        xi += xStep2
        at += aStep2
        c += 2
    }
    if (c < columns) {
        val t0 = x[xi]
        e0 += a[at] * t0
        e1 += a[at + 1] * t0
        e2 += a[at + 2] * t0
        e3 += a[at + 3] * t0
    }
    y[yOffset] += alpha * (e0 + o0)
    y[yOffset + 1] += alpha * (e1 + o1)
    y[yOffset + 2] += alpha * (e2 + o2)
    y[yOffset + 3] += alpha * (e3 + o3)
}

/** The two-row counterpart of [shortQuad]. */
internal fun shortPair(
    alpha: Double,
    a: DoubleArray,
    aOffset: Int,
    lda: Int,
    x: DoubleArray,
    xOffset: Int,
    xStride: Int,
    columns: Int,
    y: DoubleArray,
    yOffset: Int,
) {
    var e0 = 0.0
    var e1 = 0.0
    var o0 = 0.0
    var o1 = 0.0
    var c = 0
    var xi = xOffset
    var at = aOffset
    val xStep2 = 2 * xStride
    val aStep2 = 2 * lda
    while (c + 2 <= columns) {
        val t0 = x[xi]
        val t1 = x[xi + xStride]
        e0 += a[at] * t0
        e1 += a[at + 1] * t0
        o0 += a[at + lda] * t1
        o1 += a[at + lda + 1] * t1
        xi += xStep2
        at += aStep2
        c += 2
    }
    if (c < columns) {
        val t0 = x[xi]
        e0 += a[at] * t0
        e1 += a[at + 1] * t0
    }
    y[yOffset] += alpha * (e0 + o0)
    y[yOffset + 1] += alpha * (e1 + o1)
}

/**
 * A column update over one or two lane blocks of rows, with the destination held in registers across
 * every column. On a panel this short each group of columns is a single vector iteration, and a group
 * reloading what the previous one stored makes the whole call one dependency chain through memory; here
 * two chains per block run across the columns and the destination is written once.
 */
internal fun columnUpdateResident(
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
    val two = rows >= 2 * LANE
    var even0 = DoubleVector.zero(SPECIES)
    var odd0 = DoubleVector.zero(SPECIES)
    var even1 = DoubleVector.zero(SPECIES)
    var odd1 = DoubleVector.zero(SPECIES)
    var c = 0
    var xi = xOffset
    var at = aOffset
    if (two) {
        val xStep2 = 2 * xStride
        val aStep2 = 2 * lda
        while (c + 2 <= columns) {
            val t0 = DoubleVector.broadcast(SPECIES, x[xi])
            val t1 = DoubleVector.broadcast(SPECIES, x[xi + xStride])
            even0 = multiplyAdd(DoubleVector.fromArray(SPECIES, a, at), t0, even0)
            even1 = multiplyAdd(DoubleVector.fromArray(SPECIES, a, at + LANE), t0, even1)
            odd0 = multiplyAdd(DoubleVector.fromArray(SPECIES, a, at + lda), t1, odd0)
            odd1 = multiplyAdd(DoubleVector.fromArray(SPECIES, a, at + lda + LANE), t1, odd1)
            xi += xStep2
            at += aStep2
            c += 2
        }
        if (c < columns) {
            val t0 = DoubleVector.broadcast(SPECIES, x[xi])
            even0 = multiplyAdd(DoubleVector.fromArray(SPECIES, a, at), t0, even0)
            even1 = multiplyAdd(DoubleVector.fromArray(SPECIES, a, at + LANE), t0, even1)
        }
    } else {
        val xStep4 = 4 * xStride
        val aStep4 = 4 * lda
        val aStep2 = 2 * lda
        val aStep3 = 3 * lda
        val xStep2 = 2 * xStride
        val xStep3 = 3 * xStride
        while (c + 4 <= columns) {
            even0 = multiplyAdd(
                DoubleVector.fromArray(SPECIES, a, at),
                DoubleVector.broadcast(SPECIES, x[xi]),
                even0,
            )
            odd0 = multiplyAdd(
                DoubleVector.fromArray(SPECIES, a, at + lda),
                DoubleVector.broadcast(SPECIES, x[xi + xStride]),
                odd0,
            )
            even1 = multiplyAdd(
                DoubleVector.fromArray(SPECIES, a, at + aStep2),
                DoubleVector.broadcast(SPECIES, x[xi + xStep2]),
                even1,
            )
            odd1 = multiplyAdd(
                DoubleVector.fromArray(SPECIES, a, at + aStep3),
                DoubleVector.broadcast(SPECIES, x[xi + xStep3]),
                odd1,
            )
            xi += xStep4
            at += aStep4
            c += 4
        }
        while (c < columns) {
            even0 = multiplyAdd(
                DoubleVector.fromArray(SPECIES, a, at),
                DoubleVector.broadcast(SPECIES, x[xi]),
                even0,
            )
            xi += xStride
            at += lda
            c++
        }
        even0 = even0.add(even1)
        odd0 = odd0.add(odd1)
    }
    val scale = DoubleVector.broadcast(SPECIES, alpha)
    multiplyAdd(even0.add(odd0), scale, DoubleVector.fromArray(SPECIES, y, yOffset)).intoArray(y, yOffset)
    var i = LANE
    if (two) {
        multiplyAdd(even1.add(odd1), scale, DoubleVector.fromArray(SPECIES, y, yOffset + LANE))
            .intoArray(y, yOffset + LANE)
        i = 2 * LANE
    }
    if (i < rows) {
        columnUpdateShort(alpha, a, aOffset + i, lda, x, xOffset, xStride, rows - i, columns, y, yOffset + i)
    }
}

/** A dot whose operands are both strided, with four sums so the additions do not wait on each other. */
internal fun stridedDot(
    a: DoubleArray,
    aOffset: Int,
    aStride: Int,
    x: DoubleArray,
    xOffset: Int,
    xStride: Int,
    length: Int,
): Double {
    var s0 = 0.0
    var s1 = 0.0
    var s2 = 0.0
    var s3 = 0.0
    var c = 0
    var ai = aOffset
    var xi = xOffset
    val aStep2 = 2 * aStride
    val aStep3 = 3 * aStride
    val aStep4 = 4 * aStride
    val xStep2 = 2 * xStride
    val xStep3 = 3 * xStride
    val xStep4 = 4 * xStride
    while (c + 4 <= length) {
        s0 += a[ai] * x[xi]
        s1 += a[ai + aStride] * x[xi + xStride]
        s2 += a[ai + aStep2] * x[xi + xStep2]
        s3 += a[ai + aStep3] * x[xi + xStep3]
        ai += aStep4
        xi += xStep4
        c += 4
    }
    while (c < length) {
        s0 += a[ai] * x[xi]
        ai += aStride
        xi += xStride
        c++
    }
    return (s0 + s1) + (s2 + s3)
}
