@file:Suppress("LongParameterList") // a diagonal block carries its triangle, its flags and its two strides

package com.eignex.koblas.internal.jvm25.simd

import com.eignex.koblas.internal.kernels.TriangularKernels
import com.eignex.koblas.internal.kernels.scalar.ScalarTriangularKernels
import jdk.incubator.vector.DoubleVector
import jdk.incubator.vector.VectorOperators

/**
 * Vector API substitution broadcasts coefficients across independent right-hand sides; steps remain dependent.
 * Use division: a subnormal diagonal's reciprocal can overflow with a finite quotient, and zero or infinite
 * diagonals also need division semantics. Strided or incomplete groups use [ScalarTriangularKernels].
 * [implementationsFor] reports the bodies and [gathersRightHandSides] requests profitable copies.
 */
internal object SimdTriangularKernels : TriangularKernels {
    override val id: String = "jvm-simd"

    private val SPECIES = SIMD_SPECIES
    private val LANE = SPECIES.length()

    /** Stored, for the reason [SimdPanelKernels] stores its own. */
    override val name: String = "simd-substitution($LANE lanes)"

    /**
     * Group right-hand sides so the block repeatedly read during substitution stays resident.
     * This cache grouping is independent of the lane count.
     */
    private const val GROUP_BLOCKS = 4

    /** Steps a single-side substitution finishes together before one vector pass carries them on. */
    private const val GROUP = 4

    /** Lane blocks of sides a diagonal substitution carries through each step together. */
    private const val FOUR_BLOCKS = 4

    /** Narrow 2-lane units have 32 registers and carry eight blocks (16 sides) together. */
    private const val EIGHT_BLOCKS = 8

    override fun rightHandSideGroup(order: Int, sides: Int): Int {
        val recommended = (if (LANE <= 2) EIGHT_BLOCKS else GROUP_BLOCKS) * LANE
        if (sides in 1 until recommended) return sides
        return if (sides < 1) 1 else recommended
    }

    /**
     * Gather strided sides when they fill a lane block and the diagonal block has multiple steps.
     * The copy is paid once and reused through the block; fewer sides reach no vector body, and a
     * single step offers no reuse.
     */
    override fun gathersRightHandSides(rhsStride: Int, order: Int, sides: Int): Boolean =
        rhsStride != 1 && sides >= LANE && order > 1

    override fun implementationsFor(order: Int, sides: Int, contiguous: Boolean): List<String> = when {
        order <= 0 || sides <= 0 -> emptyList()
        sides == 1 && contiguous -> listOf(name)
        !contiguous || sides < LANE -> ScalarTriangularKernels.implementationsFor(order, sides, contiguous)
        sides % LANE == 0 -> listOf(name)
        else -> listOf(name) + ScalarTriangularKernels.implementationsFor(order, sides, contiguous)
    }

    /** Branch once per lane block so the substitution loops stay specialized. */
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
            // Unfused multi-block compilation exceeds the JIT budget and materializes vectors on the heap.
            while (LANE <= 2 && hardwareFusedMultiplyAdd && lane + EIGHT_BLOCKS * LANE <= bound) {
                val at = xOffset + lane
                if (solve) {
                    solveEight(t, n, base, size, transposed, lower, unitDiag, x, at, orderStride)
                } else {
                    multiplyEight(t, n, base, size, transposed, lower, unitDiag, x, at, orderStride)
                }
                lane += EIGHT_BLOCKS * LANE
            }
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

    /**
     * Walk a whole diagonal block per lane block of sides to keep repeatedly read values resident.
     * Interchanging the loops would sweep all sides between successive uses.
     */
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
        val tStep2 = 2 * tStep
        val orderStep2 = 2 * orderStride
        for (step in 0 until size) {
            val p = if (lower) step else size - 1 - step
            val at = xOffset + p * orderStride
            var acc0 = DoubleVector.fromArray(SPECIES, x, at)
            var acc1 = DoubleVector.zero(SPECIES)
            val first = if (lower) 0 else p + 1
            val last = if (lower) p else size
            var tIndex = base + if (transposed) p * n + first else first * n + p
            var from = xOffset + first * orderStride
            var q = first
            while (q + 2 <= last) {
                val c0 = DoubleVector.broadcast(SPECIES, -t[tIndex])
                val c1 = DoubleVector.broadcast(SPECIES, -t[tIndex + tStep])
                acc0 = multiplyAdd(DoubleVector.fromArray(SPECIES, x, from), c0, acc0)
                acc1 = multiplyAdd(DoubleVector.fromArray(SPECIES, x, from + orderStride), c1, acc1)
                tIndex += tStep2
                from += orderStep2
                q += 2
            }
            if (q < last) {
                val coefficient = DoubleVector.broadcast(SPECIES, -t[tIndex])
                acc0 = multiplyAdd(DoubleVector.fromArray(SPECIES, x, from), coefficient, acc0)
            }
            var accumulated = acc0.add(acc1)
            if (!unitDiag) accumulated = accumulated.div(t[base + p * n + p])
            accumulated.intoArray(x, at)
        }
    }

    /** Eight adjacent lane blocks for narrow 2-lane units (16 sides, 8 FMA chains). */
    private fun solveEight(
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
            var a4 = DoubleVector.fromArray(SPECIES, x, at + 4 * LANE)
            var a5 = DoubleVector.fromArray(SPECIES, x, at + 5 * LANE)
            var a6 = DoubleVector.fromArray(SPECIES, x, at + 6 * LANE)
            var a7 = DoubleVector.fromArray(SPECIES, x, at + 7 * LANE)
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
                a4 = multiplyAdd(DoubleVector.fromArray(SPECIES, x, from + 4 * LANE), coefficient, a4)
                a5 = multiplyAdd(DoubleVector.fromArray(SPECIES, x, from + 5 * LANE), coefficient, a5)
                a6 = multiplyAdd(DoubleVector.fromArray(SPECIES, x, from + 6 * LANE), coefficient, a6)
                a7 = multiplyAdd(DoubleVector.fromArray(SPECIES, x, from + 7 * LANE), coefficient, a7)
                tIndex += tStep
                from += orderStride
            }
            if (!unitDiag) {
                val diagonal = DoubleVector.broadcast(SPECIES, t[base + p * n + p])
                a0 = a0.div(diagonal)
                a1 = a1.div(diagonal)
                a2 = a2.div(diagonal)
                a3 = a3.div(diagonal)
                a4 = a4.div(diagonal)
                a5 = a5.div(diagonal)
                a6 = a6.div(diagonal)
                a7 = a7.div(diagonal)
            }
            a0.intoArray(x, at)
            a1.intoArray(x, at + LANE)
            a2.intoArray(x, at + 2 * LANE)
            a3.intoArray(x, at + 3 * LANE)
            a4.intoArray(x, at + 4 * LANE)
            a5.intoArray(x, at + 5 * LANE)
            a6.intoArray(x, at + 6 * LANE)
            a7.intoArray(x, at + 7 * LANE)
        }
    }

    /** Multiply counterpart of [solveEight] for narrow 2-lane units. */
    private fun multiplyEight(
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
            var a4 = DoubleVector.fromArray(SPECIES, x, at + 4 * LANE)
            var a5 = DoubleVector.fromArray(SPECIES, x, at + 5 * LANE)
            var a6 = DoubleVector.fromArray(SPECIES, x, at + 6 * LANE)
            var a7 = DoubleVector.fromArray(SPECIES, x, at + 7 * LANE)
            if (!unitDiag) {
                val diagonal = DoubleVector.broadcast(SPECIES, t[base + p * n + p])
                a0 = a0.mul(diagonal)
                a1 = a1.mul(diagonal)
                a2 = a2.mul(diagonal)
                a3 = a3.mul(diagonal)
                a4 = a4.mul(diagonal)
                a5 = a5.mul(diagonal)
                a6 = a6.mul(diagonal)
                a7 = a7.mul(diagonal)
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
                a4 = multiplyAdd(DoubleVector.fromArray(SPECIES, x, from + 4 * LANE), coefficient, a4)
                a5 = multiplyAdd(DoubleVector.fromArray(SPECIES, x, from + 5 * LANE), coefficient, a5)
                a6 = multiplyAdd(DoubleVector.fromArray(SPECIES, x, from + 6 * LANE), coefficient, a6)
                a7 = multiplyAdd(DoubleVector.fromArray(SPECIES, x, from + 7 * LANE), coefficient, a7)
                tIndex += tStep
                from += orderStride
            }
            a0.intoArray(x, at)
            a1.intoArray(x, at + LANE)
            a2.intoArray(x, at + 2 * LANE)
            a3.intoArray(x, at + 3 * LANE)
            a4.intoArray(x, at + 4 * LANE)
            a5.intoArray(x, at + 5 * LANE)
            a6.intoArray(x, at + 6 * LANE)
            a7.intoArray(x, at + 7 * LANE)
        }
    }

    /**
     * Four adjacent lane blocks form independent fused dependency chains, hiding instruction latency
     * while sharing coefficient broadcasts.
     */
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

    /** [multiplyBlock] over four adjacent lane blocks at once, for the reason [solveFour] gives. */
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

    /** The product counterpart of [solveBlock], over the steps that still hold what they arrived with. */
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
        val tStep2 = 2 * tStep
        val orderStep2 = 2 * orderStride
        for (step in 0 until size) {
            val p = if (lower) size - 1 - step else step
            val at = xOffset + p * orderStride
            val own = DoubleVector.fromArray(SPECIES, x, at)
            var acc0 = if (unitDiag) own else own.mul(t[base + p * n + p])
            var acc1 = DoubleVector.zero(SPECIES)
            val first = if (lower) 0 else p + 1
            val last = if (lower) p else size
            var tIndex = base + if (transposed) p * n + first else first * n + p
            var from = xOffset + first * orderStride
            var q = first
            while (q + 2 <= last) {
                val c0 = DoubleVector.broadcast(SPECIES, t[tIndex])
                val c1 = DoubleVector.broadcast(SPECIES, t[tIndex + tStep])
                acc0 = multiplyAdd(DoubleVector.fromArray(SPECIES, x, from), c0, acc0)
                acc1 = multiplyAdd(DoubleVector.fromArray(SPECIES, x, from + orderStride), c1, acc1)
                tIndex += tStep2
                from += orderStep2
                q += 2
            }
            if (q < last) {
                val coefficient = DoubleVector.broadcast(SPECIES, t[tIndex])
                acc0 = multiplyAdd(DoubleVector.fromArray(SPECIES, x, from), coefficient, acc0)
            }
            acc0.add(acc1).intoArray(x, at)
        }
    }

    /**
     * Vectorise one contiguous right-hand side along the block. Substitute four pivots in scalars, then update
     * or reduce the remaining rows together, avoiding a vector pass and scalar tail per pivot.
     * Line `k` starts at `base + k · n` in either orientation; transpose selects update versus reduction.
     */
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
                // Reduce each row against the steps already finished, which lie before the group.
                val from = if (lower) 0 else p0 + 1
                val until = if (lower) p0 else size
                if (until > from) {
                    dotFour(
                        -1.0, t, base + p0 * n + from, direction * n, x, xOffset + from, until - from,
                        1.0, x, xOffset + p0, direction,
                    )
                }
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
                // Carry the four finished steps into the ones after the group.
                val from = if (lower) p3 + 1 else 0
                val until = if (lower) size else p3
                if (until > from) {
                    updateFour(
                        t, base + p0 * n + from, direction * n, until - from,
                        x, xOffset + from, -x0, -x1, -x2, -x3,
                    )
                }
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

    /**
     * The multiply counterpart of [singleSolve]. Groups run from the end a step's own value is needed last,
     * and each finished step is `M(p, p) · x(p)` plus the steps after it in that order, inside the group from
     * the corner and outside it from one vector pass over inputs no group has overwritten yet.
     */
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
                // The group's columns reach the steps already finished, which lie before it in this order.
                val from = if (lower) p0 + 1 else 0
                val until = if (lower) size else p0
                if (until > from) {
                    updateFour(
                        t, base + p0 * n + from, direction * n, until - from,
                        x, xOffset + from, x0, x1, x2, x3,
                    )
                }
            }
            x[xOffset + p0] = scale(x0, t, base, n, p0, unitDiag) + entry(t, base, n, transposed, p0, p1) * x1 +
                entry(t, base, n, transposed, p0, p2) * x2 + entry(t, base, n, transposed, p0, p3) * x3
            x[xOffset + p1] = scale(x1, t, base, n, p1, unitDiag) + entry(t, base, n, transposed, p1, p2) * x2 +
                entry(t, base, n, transposed, p1, p3) * x3
            x[xOffset + p2] = scale(x2, t, base, n, p2, unitDiag) + entry(t, base, n, transposed, p2, p3) * x3
            x[xOffset + p3] = scale(x3, t, base, n, p3, unitDiag)
            if (transposed) {
                // Each row also reduces the steps not yet reached, which still hold their inputs.
                val from = if (lower) 0 else p3 + 1
                val until = if (lower) p3 else size
                if (until > from) {
                    dotFour(
                        1.0, t, base + p0 * n + from, direction * n, x, xOffset + from, until - from,
                        1.0, x, xOffset + p0, direction,
                    )
                }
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

    /** `M(i, j)`: line `j` at offset `i` untransposed, line `i` at offset `j` transposed. */
    private fun entry(t: DoubleArray, base: Int, n: Int, transposed: Boolean, i: Int, j: Int): Double =
        if (transposed) t[base + i * n + j] else t[base + j * n + i]

    private fun divide(value: Double, t: DoubleArray, base: Int, n: Int, p: Int, unitDiag: Boolean): Double =
        if (unitDiag) value else value / t[base + p * n + p]

    private fun scale(value: Double, t: DoubleArray, base: Int, n: Int, p: Int, unitDiag: Boolean): Double =
        if (unitDiag) value else t[base + p * n + p] * value

    /** The dot of two contiguous runs, the row step of [singleSolve], with two chains on a long run. */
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
