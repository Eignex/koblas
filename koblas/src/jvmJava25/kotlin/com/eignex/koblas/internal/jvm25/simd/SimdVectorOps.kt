package com.eignex.koblas.internal.jvm25.simd

import com.eignex.koblas.internal.kernels.scalar.ScalarVectorKernels
import jdk.incubator.vector.DoubleVector
import jdk.incubator.vector.IntVector
import jdk.incubator.vector.LongVector
import jdk.incubator.vector.VectorOperators
import jdk.incubator.vector.VectorSpecies
import kotlin.math.abs

internal object SimdVectorOps {
    private val SPECIES = SIMD_SPECIES

    /** Every bit but the sign bit of a double. */
    private const val SIGN_MASK = 0x7fffffffffffffffL
    private val LANE = SPECIES.length()
    private val LONG_SPECIES = SPECIES.withLanes(Long::class.java)
    private val SIGN_MASK_BITS = LongArray(LANE) { SIGN_MASK }

    // The narrow IAMAX filter is the only kernel that examines the high words of double lanes.
    private object NarrowAbsoluteBits {
        @JvmField val species: VectorSpecies<Int> = SPECIES.withLanes(Int::class.java)

        @JvmField val highWordMask = LongArray(LANE) { 0x7fffffff00000000L }
    }

    fun lanes(): Int = LANE

    /** Contiguous AXPY with compact and streaming bodies. */
    @Suppress("LongParameterList") // two independently addressed vector windows and their multiplier
    fun axpy(y: DoubleArray, yOff: Int, alpha: Double, x: DoubleArray, xOff: Int, len: Int) {
        if (alpha == 0.0) return
        if (len >= WIDE_AXPY_MIN) {
            axpyUnrolled(y, yOff, alpha, x, xOff, len)
        } else {
            updateOne(x, xOff, len, y, yOff, alpha)
        }
    }

    /** Long streaming calls amortize four independent vector updates per iteration. */
    @Suppress("LongParameterList") // two independently addressed vector windows and their multiplier
    private fun axpyUnrolled(y: DoubleArray, yOff: Int, alpha: Double, x: DoubleArray, xOff: Int, len: Int) {
        val multiplier = DoubleVector.broadcast(SPECIES, alpha)
        val unrolled = len - len % (4 * LANE)
        var i = 0
        while (i < unrolled) {
            multiplyAdd(
                DoubleVector.fromArray(SPECIES, x, xOff + i),
                multiplier,
                DoubleVector.fromArray(SPECIES, y, yOff + i),
            ).intoArray(y, yOff + i)
            multiplyAdd(
                DoubleVector.fromArray(SPECIES, x, xOff + i + LANE),
                multiplier,
                DoubleVector.fromArray(SPECIES, y, yOff + i + LANE),
            ).intoArray(y, yOff + i + LANE)
            multiplyAdd(
                DoubleVector.fromArray(SPECIES, x, xOff + i + 2 * LANE),
                multiplier,
                DoubleVector.fromArray(SPECIES, y, yOff + i + 2 * LANE),
            ).intoArray(y, yOff + i + 2 * LANE)
            multiplyAdd(
                DoubleVector.fromArray(SPECIES, x, xOff + i + 3 * LANE),
                multiplier,
                DoubleVector.fromArray(SPECIES, y, yOff + i + 3 * LANE),
            ).intoArray(y, yOff + i + 3 * LANE)
            i += 4 * LANE
        }
        updateOne(x, xOff + i, len - i, y, yOff + i, alpha)
    }

    /** Run length for four accumulators, scaled by the machine's lane count. */
    private val UNROLL_MIN = 32 * LANE

    // Peeling trades aligned loads for scalar work at both ends; short windows do not amortise it.
    private const val ALIGNMENT_MIN = 4_096
    private const val IAMAX_ALIGNMENT_MIN = 65_536
    private const val WIDE_AXPY_MIN = 65_536

    /**
     * Sum of squares over a contiguous run, loading each lane block once rather than twice as [dot] would.
     */
    fun sumOfSquares(v: DoubleArray, vOff: Int, len: Int): Double = when {
        len >= ALIGNMENT_MIN -> sumOfSquaresAligned(v, vOff, len)
        len >= UNROLL_MIN -> sumOfSquaresUnrolled(v, vOff, len)
        else -> sumOfSquaresOneChain(v, vOff, len)
    }

    private fun sumOfSquaresAligned(v: DoubleArray, vOff: Int, len: Int): Double {
        val prefix = HotSpotArrayAlignment.prefix(v, vOff, len)
        if (prefix == 0) return sumOfSquaresUnrolled(v, vOff, len)
        var head = 0.0
        for (i in 0 until prefix) {
            val value = v[vOff + i]
            head += value * value
        }
        return head + sumOfSquaresUnrolled(v, vOff + prefix, len - prefix)
    }

    private fun sumOfSquaresOneChain(v: DoubleArray, vOff: Int, len: Int): Double {
        var i = 0
        val bound = SPECIES.loopBound(len)
        var sum = DoubleVector.zero(SPECIES)
        while (i < bound) {
            val xv = DoubleVector.fromArray(SPECIES, v, vOff + i)
            sum = multiplyAdd(xv, xv, sum)
            i += LANE
        }
        var s = sum.reduceLanes(VectorOperators.ADD)
        while (i < len) {
            val value = v[vOff + i]
            s += value * value
            i++
        }
        return s
    }

    private fun sumOfSquaresUnrolled(v: DoubleArray, vOff: Int, len: Int): Double {
        if (NARROW) return sumOfSquaresEightChains(v, vOff, len)
        var s0 = DoubleVector.zero(SPECIES)
        var s1 = DoubleVector.zero(SPECIES)
        var s2 = DoubleVector.zero(SPECIES)
        var s3 = DoubleVector.zero(SPECIES)
        val unrolled = len - len % (8 * LANE)
        val vEnd = vOff + unrolled
        var index = vOff
        while (index < vEnd) {
            val x0 = DoubleVector.fromArray(SPECIES, v, index)
            val x1 = DoubleVector.fromArray(SPECIES, v, index + LANE)
            val x2 = DoubleVector.fromArray(SPECIES, v, index + 2 * LANE)
            val x3 = DoubleVector.fromArray(SPECIES, v, index + 3 * LANE)
            s0 = multiplyAdd(x0, x0, s0)
            s1 = multiplyAdd(x1, x1, s1)
            s2 = multiplyAdd(x2, x2, s2)
            s3 = multiplyAdd(x3, x3, s3)
            val x4 = DoubleVector.fromArray(SPECIES, v, index + 4 * LANE)
            val x5 = DoubleVector.fromArray(SPECIES, v, index + 5 * LANE)
            val x6 = DoubleVector.fromArray(SPECIES, v, index + 6 * LANE)
            val x7 = DoubleVector.fromArray(SPECIES, v, index + 7 * LANE)
            s0 = multiplyAdd(x4, x4, s0)
            s1 = multiplyAdd(x5, x5, s1)
            s2 = multiplyAdd(x6, x6, s2)
            s3 = multiplyAdd(x7, x7, s3)
            index += 8 * LANE
        }
        val vecEnd = vOff + SPECIES.loopBound(len)
        while (index < vecEnd) {
            val xv = DoubleVector.fromArray(SPECIES, v, index)
            s0 = multiplyAdd(xv, xv, s0)
            index += LANE
        }
        val head = s0.add(s1).add(s2.add(s3)).reduceLanes(VectorOperators.ADD)
        var tail = 0.0
        val end = vOff + len
        while (index < end) {
            val value = v[index]
            tail += value * value
            index++
        }
        return head + tail
    }

    private fun sumOfSquaresEightChains(v: DoubleArray, vOff: Int, len: Int): Double {
        var s0 = DoubleVector.zero(SPECIES)
        var s1 = DoubleVector.zero(SPECIES)
        var s2 = DoubleVector.zero(SPECIES)
        var s3 = DoubleVector.zero(SPECIES)
        var s4 = DoubleVector.zero(SPECIES)
        var s5 = DoubleVector.zero(SPECIES)
        var s6 = DoubleVector.zero(SPECIES)
        var s7 = DoubleVector.zero(SPECIES)
        val unrolled = len - len % (8 * LANE)
        val vEnd = vOff + unrolled
        var index = vOff
        while (index < vEnd) {
            val x0 = DoubleVector.fromArray(SPECIES, v, index)
            val x1 = DoubleVector.fromArray(SPECIES, v, index + LANE)
            val x2 = DoubleVector.fromArray(SPECIES, v, index + 2 * LANE)
            val x3 = DoubleVector.fromArray(SPECIES, v, index + 3 * LANE)
            val x4 = DoubleVector.fromArray(SPECIES, v, index + 4 * LANE)
            val x5 = DoubleVector.fromArray(SPECIES, v, index + 5 * LANE)
            val x6 = DoubleVector.fromArray(SPECIES, v, index + 6 * LANE)
            val x7 = DoubleVector.fromArray(SPECIES, v, index + 7 * LANE)
            s0 = multiplyAdd(x0, x0, s0)
            s1 = multiplyAdd(x1, x1, s1)
            s2 = multiplyAdd(x2, x2, s2)
            s3 = multiplyAdd(x3, x3, s3)
            s4 = multiplyAdd(x4, x4, s4)
            s5 = multiplyAdd(x5, x5, s5)
            s6 = multiplyAdd(x6, x6, s6)
            s7 = multiplyAdd(x7, x7, s7)
            index += 8 * LANE
        }
        val vecEnd = vOff + SPECIES.loopBound(len)
        while (index < vecEnd) {
            val xv = DoubleVector.fromArray(SPECIES, v, index)
            s0 = multiplyAdd(xv, xv, s0)
            index += LANE
        }
        val head = s0.add(s1).add(s2.add(s3)).add(s4.add(s5).add(s6.add(s7))).reduceLanes(VectorOperators.ADD)
        var tail = 0.0
        val end = vOff + len
        while (index < end) {
            val value = v[index]
            tail += value * value
            index++
        }
        return head + tail
    }

    /**
     * Four independent accumulators hide addition latency on long runs. [multiplyAdd] uses FMA only
     * when [hardwareFusedMultiplyAdd] enables the instruction.
     *
     * Keep short and unrolled bodies separate so the short body remains small enough for JIT inlining.
     */
    fun dot(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int, len: Int): Double = when {
        len >= ALIGNMENT_MIN -> dotAligned(a, aOff, b, bOff, len)
        len >= UNROLL_MIN -> dotUnrolled(a, aOff, b, bOff, len)
        else -> dotOneChain(a, aOff, b, bOff, len)
    }

    private fun dotAligned(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int, len: Int): Double {
        val prefix = HotSpotArrayAlignment.prefix(a, aOff, len)
        if (prefix == 0) return dotUnrolled(a, aOff, b, bOff, len)
        var head = 0.0
        for (i in 0 until prefix) head += a[aOff + i] * b[bOff + i]
        return head + dotUnrolled(a, aOff + prefix, b, bOff + prefix, len - prefix)
    }

    private fun dotOneChain(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int, len: Int): Double {
        var i = 0
        val bound = SPECIES.loopBound(len)
        var sum = DoubleVector.zero(SPECIES)
        while (i < bound) {
            val va = DoubleVector.fromArray(SPECIES, a, aOff + i)
            val vb = DoubleVector.fromArray(SPECIES, b, bOff + i)
            sum = multiplyAdd(va, vb, sum)
            i += LANE
        }
        var s = sum.reduceLanes(VectorOperators.ADD)
        while (i < len) {
            s += a[aOff + i] * b[bOff + i]
            i++
        }
        return s
    }

    /**
     * [dot] past [UNROLL_MIN], where the four chains pay for the reduce that combines them.
     * Absolute indices let C2 fold the window offsets rather than reload them inside the loop.
     * Each iteration updates every chain twice to amortise address and loop bookkeeping.
     */
    private fun dotUnrolled(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int, len: Int): Double {
        if (NARROW) return dotEightChains(a, aOff, b, bOff, len)
        var s0 = DoubleVector.zero(SPECIES)
        var s1 = DoubleVector.zero(SPECIES)
        var s2 = DoubleVector.zero(SPECIES)
        var s3 = DoubleVector.zero(SPECIES)
        val unrolled = len - len % (8 * LANE)
        val aEnd = aOff + unrolled
        var aIndex = aOff
        var bIndex = bOff
        while (aIndex < aEnd) {
            s0 = multiplyAdd(
                DoubleVector.fromArray(SPECIES, a, aIndex),
                DoubleVector.fromArray(SPECIES, b, bIndex),
                s0,
            )
            s1 = multiplyAdd(
                DoubleVector.fromArray(SPECIES, a, aIndex + LANE),
                DoubleVector.fromArray(SPECIES, b, bIndex + LANE),
                s1,
            )
            s2 = multiplyAdd(
                DoubleVector.fromArray(SPECIES, a, aIndex + 2 * LANE),
                DoubleVector.fromArray(SPECIES, b, bIndex + 2 * LANE),
                s2,
            )
            s3 = multiplyAdd(
                DoubleVector.fromArray(SPECIES, a, aIndex + 3 * LANE),
                DoubleVector.fromArray(SPECIES, b, bIndex + 3 * LANE),
                s3,
            )
            s0 = multiplyAdd(
                DoubleVector.fromArray(SPECIES, a, aIndex + 4 * LANE),
                DoubleVector.fromArray(SPECIES, b, bIndex + 4 * LANE),
                s0,
            )
            s1 = multiplyAdd(
                DoubleVector.fromArray(SPECIES, a, aIndex + 5 * LANE),
                DoubleVector.fromArray(SPECIES, b, bIndex + 5 * LANE),
                s1,
            )
            s2 = multiplyAdd(
                DoubleVector.fromArray(SPECIES, a, aIndex + 6 * LANE),
                DoubleVector.fromArray(SPECIES, b, bIndex + 6 * LANE),
                s2,
            )
            s3 = multiplyAdd(
                DoubleVector.fromArray(SPECIES, a, aIndex + 7 * LANE),
                DoubleVector.fromArray(SPECIES, b, bIndex + 7 * LANE),
                s3,
            )
            aIndex += 8 * LANE
            bIndex += 8 * LANE
        }
        val aVecEnd = aOff + SPECIES.loopBound(len)
        while (aIndex < aVecEnd) {
            s0 = multiplyAdd(
                DoubleVector.fromArray(SPECIES, a, aIndex),
                DoubleVector.fromArray(SPECIES, b, bIndex),
                s0,
            )
            aIndex += LANE
            bIndex += LANE
        }
        val head = s0.add(s1).add(s2.add(s3)).reduceLanes(VectorOperators.ADD)
        var tail = 0.0
        val end = aOff + len
        while (aIndex < end) {
            tail += a[aIndex] * b[bIndex]
            aIndex++
            bIndex++
        }
        return head + tail
    }

    /**
     * Skip blocks whose magnitudes cannot improve the current winner. Only a block with a greater
     * magnitude needs an ordered scalar search. Repeated improvements switch to the unconditional
     * reduction, so an increasing input does not make every block run both scans.
     */
    fun iamax(v: DoubleArray, vOff: Int, len: Int): Int = when {
        len >= IAMAX_ALIGNMENT_MIN -> iamaxAligned(v, vOff, len)
        len >= UNROLL_MIN -> iamaxFiltered(v, vOff, len)
        else -> iamaxReduced(v, vOff, len)
    }

    private fun iamaxAligned(v: DoubleArray, vOff: Int, len: Int): Int {
        val prefix = HotSpotArrayAlignment.prefix(v, vOff, len)
        if (prefix == 0) return iamaxFiltered(v, vOff, len)
        var bestAbs = 0.0
        var winner = 0
        for (i in 0 until prefix) {
            val magnitude = abs(v[vOff + i])
            if (magnitude > bestAbs) {
                bestAbs = magnitude
                winner = i
            }
        }
        val remaining = prefix + iamaxFiltered(v, vOff + prefix, len - prefix)
        return if (abs(v[vOff + remaining]) > bestAbs) remaining else winner
    }

    private fun iamaxFiltered(v: DoubleArray, vOff: Int, len: Int): Int {
        if (LANE == 2) return iamaxNarrowFiltered(v, vOff, len)
        val mask = LongVector.fromArray(LONG_SPECIES, SIGN_MASK_BITS, 0)
        var threshold = DoubleVector.zero(SPECIES)
        var bestAbs = 0.0
        var winner = 0
        var improvingBlocks = 0
        var index = vOff
        val end = vOff + len
        val blockEnd = end - len % (4 * LANE)
        while (index < blockEnd) {
            val a = signStripped(DoubleVector.fromArray(SPECIES, v, index), mask)
            val b = signStripped(DoubleVector.fromArray(SPECIES, v, index + LANE), mask)
            val c = signStripped(DoubleVector.fromArray(SPECIES, v, index + 2 * LANE), mask)
            val d = signStripped(DoubleVector.fromArray(SPECIES, v, index + 3 * LANE), mask)
            val candidates = a.compare(VectorOperators.GT, threshold).or(b.compare(VectorOperators.GT, threshold))
                .or(c.compare(VectorOperators.GT, threshold).or(d.compare(VectorOperators.GT, threshold)))
            if (candidates.anyTrue()) {
                val next = index + 4 * LANE
                while (index < next) {
                    val magnitude = abs(v[index])
                    if (magnitude > bestAbs) {
                        bestAbs = magnitude
                        winner = index - vOff
                    }
                    index++
                }
                improvingBlocks++
                if (improvingBlocks == 4 && index < end) {
                    val remaining = index + iamaxReduced(v, index, end - index)
                    return if (abs(v[remaining]) > bestAbs) remaining - vOff else winner
                }
                threshold = DoubleVector.broadcast(SPECIES, bestAbs)
            } else {
                improvingBlocks = 0
                index += 4 * LANE
            }
        }
        while (index < end) {
            val magnitude = abs(v[index])
            if (magnitude > bestAbs) {
                bestAbs = magnitude
                winner = index - vOff
            }
            index++
        }
        return winner
    }

    /**
     * HotSpot on x86 cannot intrinsify two-lane masks. Four integer lanes hold the high words of two
     * magnitudes, with the low words cleared. A threshold one below the winner's high word admits
     * ties in that word so the scalar search still distinguishes all 52 fraction bits. Repeated
     * candidates fall back to scalar work to bound rescans without reaching another two-lane mask.
     */
    private fun iamaxNarrowFiltered(v: DoubleArray, vOff: Int, len: Int): Int {
        val intSpecies = NarrowAbsoluteBits.species
        val maskBits = LongVector.fromArray(LONG_SPECIES, NarrowAbsoluteBits.highWordMask, 0)
        val mask = maskBits.reinterpretShape(intSpecies, 0) as IntVector
        var threshold = IntVector.broadcast(intSpecies, -1)
        var bestAbs = 0.0
        var winner = 0
        var candidateBlocks = 0
        var index = vOff
        val end = vOff + len
        val blockEnd = end - len % (8 * LANE)
        while (index < blockEnd) {
            val a = narrowSignStripped(DoubleVector.fromArray(SPECIES, v, index), mask)
            val b = narrowSignStripped(DoubleVector.fromArray(SPECIES, v, index + LANE), mask)
            val c = narrowSignStripped(DoubleVector.fromArray(SPECIES, v, index + 2 * LANE), mask)
            val d = narrowSignStripped(DoubleVector.fromArray(SPECIES, v, index + 3 * LANE), mask)
            val e = narrowSignStripped(DoubleVector.fromArray(SPECIES, v, index + 4 * LANE), mask)
            val f = narrowSignStripped(DoubleVector.fromArray(SPECIES, v, index + 5 * LANE), mask)
            val g = narrowSignStripped(DoubleVector.fromArray(SPECIES, v, index + 6 * LANE), mask)
            val h = narrowSignStripped(DoubleVector.fromArray(SPECIES, v, index + 7 * LANE), mask)
            val maximum = a.max(b).max(c.max(d)).max(e.max(f).max(g.max(h)))
            if (maximum.compare(VectorOperators.GT, threshold).anyTrue()) {
                val next = index + 8 * LANE
                while (index < next) {
                    val magnitude = abs(v[index])
                    if (magnitude > bestAbs) {
                        bestAbs = magnitude
                        winner = index - vOff
                    }
                    index++
                }
                candidateBlocks++
                if (candidateBlocks == 4 && index < end) {
                    val remaining = index + ScalarVectorKernels.iamax(v, index, end - index, 1)
                    return if (abs(v[remaining]) > bestAbs) remaining - vOff else winner
                }
                threshold = IntVector.broadcast(intSpecies, (bestAbs.toRawBits() ushr 32).toInt() - 1)
            } else {
                candidateBlocks = 0
                index += 8 * LANE
            }
        }
        while (index < end) {
            val magnitude = abs(v[index])
            if (magnitude > bestAbs) {
                bestAbs = magnitude
                winner = index - vOff
            }
            index++
        }
        return winner
    }

    /** Unconditional magnitude reduction and ordered index search for short or frequently improving input. */
    private fun iamaxReduced(v: DoubleArray, vOff: Int, len: Int): Int {
        if (LANE == 2) return ScalarVectorKernels.iamax(v, vOff, len, 1)
        if (len == 0) return -1
        val mask = LongVector.fromArray(LONG_SPECIES, SIGN_MASK_BITS, 0)
        val bound = vOff + SPECIES.loopBound(len)
        val end = vOff + len
        var maximum = DoubleVector.zero(SPECIES)
        var second = DoubleVector.zero(SPECIES)
        var third = DoubleVector.zero(SPECIES)
        var fourth = DoubleVector.zero(SPECIES)
        var index = vOff
        val quadEnd = vOff + len - len % (4 * LANE)
        while (index < quadEnd) {
            val a = signStripped(DoubleVector.fromArray(SPECIES, v, index), mask)
            val b = signStripped(DoubleVector.fromArray(SPECIES, v, index + LANE), mask)
            val c = signStripped(DoubleVector.fromArray(SPECIES, v, index + 2 * LANE), mask)
            val d = signStripped(DoubleVector.fromArray(SPECIES, v, index + 3 * LANE), mask)
            maximum = maximum.blend(a, a.compare(VectorOperators.GT, maximum))
            second = second.blend(b, b.compare(VectorOperators.GT, second))
            third = third.blend(c, c.compare(VectorOperators.GT, third))
            fourth = fourth.blend(d, d.compare(VectorOperators.GT, fourth))
            index += 4 * LANE
        }
        maximum = maximum.max(second).max(third.max(fourth))
        while (index < bound) {
            val values = signStripped(DoubleVector.fromArray(SPECIES, v, index), mask)
            maximum = maximum.blend(values, values.compare(VectorOperators.GT, maximum))
            index += LANE
        }
        var bestAbs = maximum.reduceLanes(VectorOperators.MAX)
        while (index < end) {
            val magnitude = abs(v[index])
            if (magnitude > bestAbs) bestAbs = magnitude
            index++
        }
        if (bestAbs == 0.0) return 0
        index = vOff
        while (index < bound) {
            val matches = signStripped(DoubleVector.fromArray(SPECIES, v, index), mask).eq(bestAbs)
            if (matches.anyTrue()) return index - vOff + matches.firstTrue()
            index += LANE
        }
        while (index < end) {
            if (abs(v[index]) == bestAbs) return index - vOff
            index++
        }
        return 0
    }

    /**
     * A lane-wise absolute value, as a mask over the sign bit rather than a branch.
     *
     * Inline because a helper returning a [DoubleVector] the JIT declines to inline makes the vector a heap
     * object, and the loop then allocates once per iteration. Explicit species let C2 eliminate carrier arrays.
     */
    @Suppress("NOTHING_TO_INLINE")
    private inline fun signStripped(v: DoubleVector, mask: LongVector): DoubleVector =
        (v.reinterpretShape(LONG_SPECIES, 0) as LongVector).and(mask).reinterpretShape(SPECIES, 0) as DoubleVector

    /** Inline so the returned integer vector remains a register value at the narrow filter's load site. */
    @Suppress("NOTHING_TO_INLINE")
    private inline fun narrowSignStripped(v: DoubleVector, mask: IntVector): IntVector =
        (v.reinterpretShape(NarrowAbsoluteBits.species, 0) as IntVector).and(mask)

    /**
     * Explicit lanes permit the reordered floating-point reduction that HotSpot will not generate
     * from a scalar loop. Four accumulators hide dependency latency as in [dot].
     */
    fun asum(v: DoubleArray, vOff: Int, len: Int): Double = when {
        len >= ALIGNMENT_MIN -> asumAligned(v, vOff, len)
        len >= UNROLL_MIN -> asumUnrolled(v, vOff, len)
        else -> asumOneChain(v, vOff, len)
    }

    private fun asumAligned(v: DoubleArray, vOff: Int, len: Int): Double {
        val prefix = HotSpotArrayAlignment.prefix(v, vOff, len)
        if (prefix == 0) return asumUnrolled(v, vOff, len)
        var head = 0.0
        for (i in 0 until prefix) head += abs(v[vOff + i])
        return head + asumUnrolled(v, vOff + prefix, len - prefix)
    }

    private fun asumOneChain(v: DoubleArray, vOff: Int, len: Int): Double {
        val mask = LongVector.fromArray(LONG_SPECIES, SIGN_MASK_BITS, 0)
        var i = 0
        val bound = SPECIES.loopBound(len)
        var sum = DoubleVector.zero(SPECIES)
        while (i < bound) {
            sum = sum.add(signStripped(DoubleVector.fromArray(SPECIES, v, vOff + i), mask))
            i += LANE
        }
        var s = sum.reduceLanes(VectorOperators.ADD)
        while (i < len) {
            s += abs(v[vOff + i])
            i++
        }
        return s
    }

    /** [asum] past [UNROLL_MIN], where the four chains pay for the reduce that combines them. */
    private fun asumUnrolled(v: DoubleArray, vOff: Int, len: Int): Double {
        if (NARROW) return asumEightChains(v, vOff, len)
        val mask = LongVector.fromArray(LONG_SPECIES, SIGN_MASK_BITS, 0)
        var s0 = DoubleVector.zero(SPECIES)
        var s1 = DoubleVector.zero(SPECIES)
        var s2 = DoubleVector.zero(SPECIES)
        var s3 = DoubleVector.zero(SPECIES)
        val bound = vOff + len - len % (8 * LANE)
        var index = vOff
        while (index < bound) {
            s0 = s0.add(signStripped(DoubleVector.fromArray(SPECIES, v, index), mask))
            s1 = s1.add(signStripped(DoubleVector.fromArray(SPECIES, v, index + LANE), mask))
            s2 = s2.add(signStripped(DoubleVector.fromArray(SPECIES, v, index + 2 * LANE), mask))
            s3 = s3.add(signStripped(DoubleVector.fromArray(SPECIES, v, index + 3 * LANE), mask))
            s0 = s0.add(signStripped(DoubleVector.fromArray(SPECIES, v, index + 4 * LANE), mask))
            s1 = s1.add(signStripped(DoubleVector.fromArray(SPECIES, v, index + 5 * LANE), mask))
            s2 = s2.add(signStripped(DoubleVector.fromArray(SPECIES, v, index + 6 * LANE), mask))
            s3 = s3.add(signStripped(DoubleVector.fromArray(SPECIES, v, index + 7 * LANE), mask))
            index += 8 * LANE
        }
        val head = s0.add(s1).add(s2.add(s3)).reduceLanes(VectorOperators.ADD)
        // Keep the bounded remainder free of Vector API carrier allocations while breaking add latency.
        var t0 = 0.0
        var t1 = 0.0
        var t2 = 0.0
        var t3 = 0.0
        val end = vOff + len
        while (index + 4 <= end) {
            t0 += abs(v[index])
            t1 += abs(v[index + 1])
            t2 += abs(v[index + 2])
            t3 += abs(v[index + 3])
            index += 4
        }
        while (index < end) {
            t0 += abs(v[index])
            index++
        }
        return head + ((t0 + t1) + (t2 + t3))
    }

    /**
     * Whether a long reduction carries eight chains rather than four. A vector of two lanes holds too few
     * values for four chains to cover the add latency on a core with several FMA pipes, which the measured
     * Apple and NEON hosts have; wider vectors already keep enough in flight with four.
     */
    private val NARROW = LANE <= 2

    /** [dotUnrolled] for [NARROW] vectors: eight chains, each updated once per iteration. */
    private fun dotEightChains(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int, len: Int): Double {
        var s0 = DoubleVector.zero(SPECIES)
        var s1 = DoubleVector.zero(SPECIES)
        var s2 = DoubleVector.zero(SPECIES)
        var s3 = DoubleVector.zero(SPECIES)
        var s4 = DoubleVector.zero(SPECIES)
        var s5 = DoubleVector.zero(SPECIES)
        var s6 = DoubleVector.zero(SPECIES)
        var s7 = DoubleVector.zero(SPECIES)
        val unrolled = len - len % (8 * LANE)
        val aEnd = aOff + unrolled
        var aIndex = aOff
        var bIndex = bOff
        while (aIndex < aEnd) {
            s0 = multiplyAdd(DoubleVector.fromArray(SPECIES, a, aIndex), DoubleVector.fromArray(SPECIES, b, bIndex), s0)
            s1 = multiplyAdd(
                DoubleVector.fromArray(SPECIES, a, aIndex + LANE),
                DoubleVector.fromArray(SPECIES, b, bIndex + LANE),
                s1,
            )
            s2 = multiplyAdd(
                DoubleVector.fromArray(SPECIES, a, aIndex + 2 * LANE),
                DoubleVector.fromArray(SPECIES, b, bIndex + 2 * LANE),
                s2,
            )
            s3 = multiplyAdd(
                DoubleVector.fromArray(SPECIES, a, aIndex + 3 * LANE),
                DoubleVector.fromArray(SPECIES, b, bIndex + 3 * LANE),
                s3,
            )
            s4 = multiplyAdd(
                DoubleVector.fromArray(SPECIES, a, aIndex + 4 * LANE),
                DoubleVector.fromArray(SPECIES, b, bIndex + 4 * LANE),
                s4,
            )
            s5 = multiplyAdd(
                DoubleVector.fromArray(SPECIES, a, aIndex + 5 * LANE),
                DoubleVector.fromArray(SPECIES, b, bIndex + 5 * LANE),
                s5,
            )
            s6 = multiplyAdd(
                DoubleVector.fromArray(SPECIES, a, aIndex + 6 * LANE),
                DoubleVector.fromArray(SPECIES, b, bIndex + 6 * LANE),
                s6,
            )
            s7 = multiplyAdd(
                DoubleVector.fromArray(SPECIES, a, aIndex + 7 * LANE),
                DoubleVector.fromArray(SPECIES, b, bIndex + 7 * LANE),
                s7,
            )
            aIndex += 8 * LANE
            bIndex += 8 * LANE
        }
        val aVecEnd = aOff + SPECIES.loopBound(len)
        while (aIndex < aVecEnd) {
            s0 = multiplyAdd(
                DoubleVector.fromArray(SPECIES, a, aIndex),
                DoubleVector.fromArray(SPECIES, b, bIndex),
                s0,
            )
            aIndex += LANE
            bIndex += LANE
        }
        val head = s0.add(s1).add(s2.add(s3)).add(s4.add(s5).add(s6.add(s7))).reduceLanes(VectorOperators.ADD)
        var tail = 0.0
        val end = aOff + len
        while (aIndex < end) {
            tail += a[aIndex] * b[bIndex]
            aIndex++
            bIndex++
        }
        return head + tail
    }

    /** [asumUnrolled] for [NARROW] vectors, for the same reason as [dotEightChains]. */
    private fun asumEightChains(v: DoubleArray, vOff: Int, len: Int): Double {
        val mask = LongVector.fromArray(LONG_SPECIES, SIGN_MASK_BITS, 0)
        var s0 = DoubleVector.zero(SPECIES)
        var s1 = DoubleVector.zero(SPECIES)
        var s2 = DoubleVector.zero(SPECIES)
        var s3 = DoubleVector.zero(SPECIES)
        var s4 = DoubleVector.zero(SPECIES)
        var s5 = DoubleVector.zero(SPECIES)
        var s6 = DoubleVector.zero(SPECIES)
        var s7 = DoubleVector.zero(SPECIES)
        val bound = vOff + len - len % (8 * LANE)
        var index = vOff
        while (index < bound) {
            s0 = s0.add(signStripped(DoubleVector.fromArray(SPECIES, v, index), mask))
            s1 = s1.add(signStripped(DoubleVector.fromArray(SPECIES, v, index + LANE), mask))
            s2 = s2.add(signStripped(DoubleVector.fromArray(SPECIES, v, index + 2 * LANE), mask))
            s3 = s3.add(signStripped(DoubleVector.fromArray(SPECIES, v, index + 3 * LANE), mask))
            s4 = s4.add(signStripped(DoubleVector.fromArray(SPECIES, v, index + 4 * LANE), mask))
            s5 = s5.add(signStripped(DoubleVector.fromArray(SPECIES, v, index + 5 * LANE), mask))
            s6 = s6.add(signStripped(DoubleVector.fromArray(SPECIES, v, index + 6 * LANE), mask))
            s7 = s7.add(signStripped(DoubleVector.fromArray(SPECIES, v, index + 7 * LANE), mask))
            index += 8 * LANE
        }
        val head = s0.add(s1).add(s2.add(s3)).add(s4.add(s5).add(s6.add(s7))).reduceLanes(VectorOperators.ADD)
        var t0 = 0.0
        var t1 = 0.0
        var t2 = 0.0
        var t3 = 0.0
        val end = vOff + len
        while (index + 4 <= end) {
            t0 += abs(v[index])
            t1 += abs(v[index + 1])
            t2 += abs(v[index + 2])
            t3 += abs(v[index + 3])
            index += 4
        }
        while (index < end) {
            t0 += abs(v[index])
            index++
        }
        return head + ((t0 + t1) + (t2 + t3))
    }
}
