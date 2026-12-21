@file:Suppress("LongParameterList")

package com.eignex.koblas.internal.jvm25.simd

import com.eignex.koblas.internal.kernels.TriangularKernels
import com.eignex.koblas.internal.kernels.scalar.ScalarTriangularKernels
import jdk.incubator.vector.DoubleVector
import jdk.incubator.vector.VectorOperators

// Divide directly. The reciprocal of a subnormal diagonal can overflow even when the quotient is finite.
internal object SimdTriangularKernels : TriangularKernels {
    override val id: String = "jvm-simd"

    private val SPECIES = SIMD_SPECIES
    private val LANE = SPECIES.length()

    override val name: String = "simd-substitution($LANE lanes)"

    // Bound the group so repeated substitutions reuse cached right-hand sides.
    private const val GROUP_BLOCKS = 4

    private const val GROUP = 4

    private const val FOUR_BLOCKS = 4

    override fun rightHandSideGroup(order: Int, sides: Int): Int {
        val recommended = GROUP_BLOCKS * LANE
        if (sides in 1 until recommended) return sides
        return if (sides < 1) 1 else recommended
    }

    // Gather only when multiple steps can reuse a full vector of right-hand sides.
    override fun gathersRightHandSides(rhsStride: Int, order: Int, sides: Int): Boolean =
        rhsStride != 1 && sides >= LANE && order > 1

    override fun implementationsFor(order: Int, sides: Int, contiguous: Boolean): List<String> = when {
        order <= 0 || sides <= 0 -> emptyList()
        sides == 1 && contiguous -> listOf(name)
        !contiguous || sides < LANE -> ScalarTriangularKernels.implementationsFor(order, sides, contiguous)
        sides % LANE == 0 -> listOf(name)
        else -> listOf(name) + ScalarTriangularKernels.implementationsFor(order, sides, contiguous)
    }

    override fun diagonal(
        solve: Boolean,
        t: DoubleArray,
        n: Int,
        start: Int,
        size: Int,
        transposed: Boolean,
        lower: Boolean,
        unitDiag: Boolean,
        x: DoubleArray,
        xOffset: Int,
        orderStride: Int,
        rhsStride: Int,
        sides: Int,
        tOffset: Int,
    ) {
        if (size <= 0 || sides <= 0) return
        val base = tOffset + start + start * n
        if (sides == 1 && orderStride == 1) {
            if (solve) {
                singleSolve(t, n, base, size, transposed, lower, unitDiag, x, xOffset)
            } else {
                singleMultiply(t, n, base, size, transposed, lower, unitDiag, x, xOffset)
            }
            return
        }
        var lane = 0
        if (rhsStride == 1 && sides >= LANE) {
            val bound = sides - sides % LANE
            // Unfused four-block compilation exceeds the JIT budget and materializes vectors on the heap.
            while (hardwareFusedMultiplyAdd && lane + FOUR_BLOCKS * LANE <= bound) {
                val at = xOffset + lane
                if (solve) {
                    solveFour(t, n, base, size, transposed, lower, unitDiag, x, at, orderStride)
                } else {
                    multiplyFour(t, n, base, size, transposed, lower, unitDiag, x, at, orderStride)
                }
                lane += FOUR_BLOCKS * LANE
            }
            while (lane < bound) {
                val at = xOffset + lane
                if (solve) {
                    solveBlock(t, n, base, size, transposed, lower, unitDiag, x, at, orderStride)
                } else {
                    multiplyBlock(t, n, base, size, transposed, lower, unitDiag, x, at, orderStride)
                }
                lane += LANE
            }
        }
        if (lane == sides) return
        val from = xOffset + lane * rhsStride
        ScalarTriangularKernels.diagonal(
            solve, t, n, start, size, transposed, lower, unitDiag, x, from,
            orderStride, rhsStride, sides - lane, tOffset,
        )
    }

    // Swapping these loops would scan every right-hand side between uses of the same block.
    private fun solveBlock(
        t: DoubleArray,
        n: Int,
        base: Int,
        size: Int,
        transposed: Boolean,
        lower: Boolean,
        unitDiag: Boolean,
        x: DoubleArray,
        xOffset: Int,
        orderStride: Int,
    ) {
        val tStep = if (transposed) 1 else n
        for (step in 0 until size) {
            val p = if (lower) step else size - 1 - step
            val at = xOffset + p * orderStride
            var accumulated = DoubleVector.fromArray(SPECIES, x, at)
            val first = if (lower) 0 else p + 1
            val last = if (lower) p else size
            var tIndex = base + if (transposed) p * n + first else first * n + p
            var from = xOffset + first * orderStride
            for (q in first until last) {
                val coefficient = DoubleVector.broadcast(SPECIES, -t[tIndex])
                accumulated = multiplyAdd(DoubleVector.fromArray(SPECIES, x, from), coefficient, accumulated)
                tIndex += tStep
                from += orderStride
            }
            if (!unitDiag) accumulated = accumulated.div(t[base + p * n + p])
            accumulated.intoArray(x, at)
        }
    }

    // Four independent chains hide FMA latency and share coefficient broadcasts.
    private fun solveFour(
        t: DoubleArray,
        n: Int,
        base: Int,
        size: Int,
        transposed: Boolean,
        lower: Boolean,
        unitDiag: Boolean,
        x: DoubleArray,
        xOffset: Int,
        orderStride: Int,
    ) {
        val tStep = if (transposed) 1 else n
        for (step in 0 until size) {
            val p = if (lower) step else size - 1 - step
            val at = xOffset + p * orderStride
            var a0 = DoubleVector.fromArray(SPECIES, x, at)
            var a1 = DoubleVector.fromArray(SPECIES, x, at + LANE)
            var a2 = DoubleVector.fromArray(SPECIES, x, at + 2 * LANE)
            var a3 = DoubleVector.fromArray(SPECIES, x, at + 3 * LANE)
            val first = if (lower) 0 else p + 1
            val last = if (lower) p else size
            var tIndex = base + if (transposed) p * n + first else first * n + p
            var from = xOffset + first * orderStride
            for (q in first until last) {
                val coefficient = DoubleVector.broadcast(SPECIES, -t[tIndex])
                a0 = multiplyAdd(DoubleVector.fromArray(SPECIES, x, from), coefficient, a0)
                a1 = multiplyAdd(DoubleVector.fromArray(SPECIES, x, from + LANE), coefficient, a1)
                a2 = multiplyAdd(DoubleVector.fromArray(SPECIES, x, from + 2 * LANE), coefficient, a2)
                a3 = multiplyAdd(DoubleVector.fromArray(SPECIES, x, from + 3 * LANE), coefficient, a3)
                tIndex += tStep
                from += orderStride
            }
            if (!unitDiag) {
                val diagonal = DoubleVector.broadcast(SPECIES, t[base + p * n + p])
                a0 = a0.div(diagonal)
                a1 = a1.div(diagonal)
                a2 = a2.div(diagonal)
                a3 = a3.div(diagonal)
            }
            a0.intoArray(x, at)
            a1.intoArray(x, at + LANE)
            a2.intoArray(x, at + 2 * LANE)
            a3.intoArray(x, at + 3 * LANE)
        }
    }

    private fun multiplyFour(
        t: DoubleArray,
        n: Int,
        base: Int,
        size: Int,
        transposed: Boolean,
        lower: Boolean,
        unitDiag: Boolean,
        x: DoubleArray,
        xOffset: Int,
        orderStride: Int,
    ) {
        val tStep = if (transposed) 1 else n
        for (step in 0 until size) {
            val p = if (lower) size - 1 - step else step
            val at = xOffset + p * orderStride
            var a0 = DoubleVector.fromArray(SPECIES, x, at)
            var a1 = DoubleVector.fromArray(SPECIES, x, at + LANE)
            var a2 = DoubleVector.fromArray(SPECIES, x, at + 2 * LANE)
            var a3 = DoubleVector.fromArray(SPECIES, x, at + 3 * LANE)
            if (!unitDiag) {
                val diagonal = DoubleVector.broadcast(SPECIES, t[base + p * n + p])
                a0 = a0.mul(diagonal)
                a1 = a1.mul(diagonal)
                a2 = a2.mul(diagonal)
                a3 = a3.mul(diagonal)
            }
            val first = if (lower) 0 else p + 1
            val last = if (lower) p else size
            var tIndex = base + if (transposed) p * n + first else first * n + p
            var from = xOffset + first * orderStride
            for (q in first until last) {
                val coefficient = DoubleVector.broadcast(SPECIES, t[tIndex])
                a0 = multiplyAdd(DoubleVector.fromArray(SPECIES, x, from), coefficient, a0)
                a1 = multiplyAdd(DoubleVector.fromArray(SPECIES, x, from + LANE), coefficient, a1)
                a2 = multiplyAdd(DoubleVector.fromArray(SPECIES, x, from + 2 * LANE), coefficient, a2)
                a3 = multiplyAdd(DoubleVector.fromArray(SPECIES, x, from + 3 * LANE), coefficient, a3)
                tIndex += tStep
                from += orderStride
            }
            a0.intoArray(x, at)
            a1.intoArray(x, at + LANE)
            a2.intoArray(x, at + 2 * LANE)
            a3.intoArray(x, at + 3 * LANE)
        }
    }

    private fun multiplyBlock(
        t: DoubleArray,
        n: Int,
        base: Int,
        size: Int,
        transposed: Boolean,
        lower: Boolean,
        unitDiag: Boolean,
        x: DoubleArray,
        xOffset: Int,
        orderStride: Int,
    ) {
        val tStep = if (transposed) 1 else n
        for (step in 0 until size) {
            val p = if (lower) size - 1 - step else step
            val at = xOffset + p * orderStride
            val own = DoubleVector.fromArray(SPECIES, x, at)
            var accumulated = if (unitDiag) own else own.mul(t[base + p * n + p])
            val first = if (lower) 0 else p + 1
            val last = if (lower) p else size
            var tIndex = base + if (transposed) p * n + first else first * n + p
            var from = xOffset + first * orderStride
            for (q in first until last) {
                val coefficient = DoubleVector.broadcast(SPECIES, t[tIndex])
                accumulated = multiplyAdd(DoubleVector.fromArray(SPECIES, x, from), coefficient, accumulated)
                tIndex += tStep
                from += orderStride
            }
            accumulated.intoArray(x, at)
        }
    }

    // Solve four pivots in scalars before updating or reducing the remaining rows in one vector pass.
    private fun singleSolve(
        t: DoubleArray,
        n: Int,
        base: Int,
        size: Int,
        transposed: Boolean,
        lower: Boolean,
        unitDiag: Boolean,
        x: DoubleArray,
        xOffset: Int,
    ) {
        val direction = if (lower) 1 else -1
        var done = 0
        while (size - done >= GROUP) {
            val p0 = if (lower) done else size - 1 - done
            val p1 = p0 + direction
            val p2 = p0 + 2 * direction
            val p3 = p0 + 3 * direction
            if (transposed) {
                val from = if (lower) 0 else p0 + 1
                val until = if (lower) p0 else size
                dotFour(
                    -1.0, t, base + p0 * n + from, direction * n, x, xOffset + from, until - from,
                    1.0, x, xOffset + p0, direction,
                )
            }
            val x0 = divide(x[xOffset + p0], t, base, n, p0, unitDiag)
            val x1 = divide(x[xOffset + p1] - entry(t, base, n, transposed, p1, p0) * x0, t, base, n, p1, unitDiag)
            val x2 = divide(
                x[xOffset + p2] - entry(
                    t,
                    base,
                    n,
                    transposed,
                    p2,
                    p0,
                ) * x0 - entry(t, base, n, transposed, p2, p1) * x1,
                t,
                base,
                n,
                p2,
                unitDiag,
            )
            val x3 = divide(
                x[xOffset + p3] - entry(t, base, n, transposed, p3, p0) * x0 -
                    entry(t, base, n, transposed, p3, p1) * x1 - entry(t, base, n, transposed, p3, p2) * x2,
                t,
                base,
                n,
                p3,
                unitDiag,
            )
            x[xOffset + p0] = x0
            x[xOffset + p1] = x1
            x[xOffset + p2] = x2
            x[xOffset + p3] = x3
            if (!transposed) {
                val from = if (lower) p3 + 1 else 0
                val until = if (lower) size else p3
                updateFour(t, base + p0 * n + from, direction * n, until - from, x, xOffset + from, -x0, -x1, -x2, -x3)
            }
            done += GROUP
        }
        for (step in done until size) {
            val p = if (lower) step else size - 1 - step
            if (transposed) {
                val from = if (lower) 0 else p + 1
                val until = if (lower) p else size
                x[xOffset + p] -= runDot(t, base + p * n + from, x, xOffset + from, until - from)
                x[xOffset + p] = divide(x[xOffset + p], t, base, n, p, unitDiag)
            } else {
                val value = divide(x[xOffset + p], t, base, n, p, unitDiag)
                x[xOffset + p] = value
                val from = if (lower) p + 1 else 0
                val until = if (lower) size else p
                updateOne(t, base + p * n + from, until - from, x, xOffset + from, -value)
            }
        }
    }

    // Reverse the solve order so each group reads its inputs before another group overwrites them.
    private fun singleMultiply(
        t: DoubleArray,
        n: Int,
        base: Int,
        size: Int,
        transposed: Boolean,
        lower: Boolean,
        unitDiag: Boolean,
        x: DoubleArray,
        xOffset: Int,
    ) {
        val direction = if (lower) -1 else 1
        var done = 0
        while (size - done >= GROUP) {
            val p0 = if (lower) size - 1 - done else done
            val p1 = p0 + direction
            val p2 = p0 + 2 * direction
            val p3 = p0 + 3 * direction
            val x0 = x[xOffset + p0]
            val x1 = x[xOffset + p1]
            val x2 = x[xOffset + p2]
            val x3 = x[xOffset + p3]
            if (!transposed) {
                val from = if (lower) p0 + 1 else 0
                val until = if (lower) size else p0
                updateFour(t, base + p0 * n + from, direction * n, until - from, x, xOffset + from, x0, x1, x2, x3)
            }
            x[xOffset + p0] = scale(x0, t, base, n, p0, unitDiag) + entry(t, base, n, transposed, p0, p1) * x1 +
                entry(t, base, n, transposed, p0, p2) * x2 + entry(t, base, n, transposed, p0, p3) * x3
            x[xOffset + p1] = scale(x1, t, base, n, p1, unitDiag) + entry(t, base, n, transposed, p1, p2) * x2 +
                entry(t, base, n, transposed, p1, p3) * x3
            x[xOffset + p2] = scale(x2, t, base, n, p2, unitDiag) + entry(t, base, n, transposed, p2, p3) * x3
            x[xOffset + p3] = scale(x3, t, base, n, p3, unitDiag)
            if (transposed) {
                val from = if (lower) 0 else p3 + 1
                val until = if (lower) p3 else size
                dotFour(
                    1.0, t, base + p0 * n + from, direction * n, x, xOffset + from, until - from,
                    1.0, x, xOffset + p0, direction,
                )
            }
            done += GROUP
        }
        for (step in done until size) {
            val p = if (lower) size - 1 - step else step
            val own = x[xOffset + p]
            val scaled = scale(own, t, base, n, p, unitDiag)
            if (transposed) {
                val from = if (lower) 0 else p + 1
                val until = if (lower) p else size
                x[xOffset + p] = scaled + runDot(t, base + p * n + from, x, xOffset + from, until - from)
            } else {
                x[xOffset + p] = scaled
                val from = if (lower) p + 1 else 0
                val until = if (lower) size else p
                updateOne(t, base + p * n + from, until - from, x, xOffset + from, own)
            }
        }
    }

    private fun entry(t: DoubleArray, base: Int, n: Int, transposed: Boolean, i: Int, j: Int): Double =
        if (transposed) t[base + i * n + j] else t[base + j * n + i]

    private fun divide(value: Double, t: DoubleArray, base: Int, n: Int, p: Int, unitDiag: Boolean): Double =
        if (unitDiag) value else value / t[base + p * n + p]

    private fun scale(value: Double, t: DoubleArray, base: Int, n: Int, p: Int, unitDiag: Boolean): Double =
        if (unitDiag) value else t[base + p * n + p] * value

    private fun runDot(t: DoubleArray, tFrom: Int, x: DoubleArray, xFrom: Int, length: Int): Double {
        var i = 0
        var sum = 0.0
        val bound = SPECIES.loopBound(length)
        if (bound > 0) {
            var even = DoubleVector.zero(SPECIES)
            var odd = DoubleVector.zero(SPECIES)
            while (i + 2 * LANE <= bound) {
                even = multiplyAdd(
                    DoubleVector.fromArray(SPECIES, t, tFrom + i),
                    DoubleVector.fromArray(SPECIES, x, xFrom + i),
                    even,
                )
                odd = multiplyAdd(
                    DoubleVector.fromArray(SPECIES, t, tFrom + i + LANE),
                    DoubleVector.fromArray(SPECIES, x, xFrom + i + LANE),
                    odd,
                )
                i += 2 * LANE
            }
            if (i < bound) {
                even = multiplyAdd(
                    DoubleVector.fromArray(SPECIES, t, tFrom + i),
                    DoubleVector.fromArray(SPECIES, x, xFrom + i),
                    even,
                )
                i += LANE
            }
            sum = even.add(odd).reduceLanes(VectorOperators.ADD)
        }
        while (i < length) {
            sum += t[tFrom + i] * x[xFrom + i]
            i++
        }
        return sum
    }
}
