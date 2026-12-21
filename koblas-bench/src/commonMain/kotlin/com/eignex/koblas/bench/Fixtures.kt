package com.eignex.koblas.bench

import kotlin.math.abs

internal const val FIXTURE_SEED: Long = 0x243f6a8885a308d3L
private const val REFERENCE_TOLERANCE: Double = 1e-9

internal class PortableRandom(seed: Long) {
    private var state = seed

    fun nextLong(): Long {
        state += -7046029254386353131L
        return mix(state)
    }

    fun nextDouble(): Double = (nextLong().ushr(11).toDouble() * 2.220446049250313e-16) - 1.0
}

internal object Fixtures {
    fun stream(operand: Int): PortableRandom = PortableRandom(
        FIXTURE_SEED xor (operand.toLong() * -7046029254386353131L),
    )

    fun vector(size: Int, operand: Int): DoubleArray = DoubleArray(size).also { values ->
        val random = stream(operand)
        for (i in values.indices) values[i] = random.nextDouble()
    }

    fun matrix(rows: Int, cols: Int, operand: Int): DoubleArray = vector(entryCount(rows, cols), operand)

    fun triangular(order: Int, operand: Int, lower: Boolean): DoubleArray {
        val values = matrix(order, order, operand)
        for (j in 0 until order) {
            for (i in 0 until order) {
                val at = i + j * order
                if ((lower && i < j) || (!lower && i > j)) {
                    values[at] = 0.0
                } else if (i != j) {
                    // Bound the off-diagonal row norm even with an implicit unit diagonal. Otherwise large
                    // solves amplify legal accumulation differences beyond the reference comparison's bound.
                    values[at] /= 2.0 * maxOf(1, order)
                }
            }
        }
        for (i in 0 until order) {
            val diag = i + i * order
            values[diag] = 2.0 + abs(values[diag])
        }
        return values
    }
}

internal fun entryCount(rows: Int, cols: Int): Int {
    val count = rows.toLong() * cols.toLong()
    require(count in 0..Int.MAX_VALUE) { "matrix shape ${rows}x$cols exceeds array capacity" }
    return count.toInt()
}

/** Fails when [actual] differs from [expected] anywhere in the whole buffer. */
internal fun checkClose(expected: DoubleArray, actual: DoubleArray, what: String) {
    check(expected.size == actual.size) { "$what: ${actual.size} entries, expected ${expected.size}" }
    for (i in expected.indices) {
        val bound = REFERENCE_TOLERANCE * maxOf(1.0, abs(expected[i]))
        check(abs(expected[i] - actual[i]) <= bound) { "$what at $i: ${actual[i]}, expected ${expected[i]}" }
    }
}

/** SplitMix finalizer for the deterministic fixture stream. */
private fun mix(input: Long): Long {
    var z = input
    z = (z xor (z ushr 30)) * -4658895280553007687L
    z = (z xor (z ushr 27)) * -7723592293110705685L
    return z xor (z ushr 31)
}
