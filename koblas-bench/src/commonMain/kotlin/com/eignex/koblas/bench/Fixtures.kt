package com.eignex.koblas.bench

import com.eignex.koblas.*
import com.eignex.koblas.internal.storage.entryCount

internal const val FIXTURE_SEED: Long = 0x243f6a8885a308d3L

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
        FIXTURE_SEED xor (operand.toLong() * -7046029254386353131L))

    fun vector(size: Int, operand: Int): DoubleArray = DoubleArray(size).also { values ->
        val random = stream(operand)
        for (i in values.indices) values[i] = random.nextDouble()
    }

    fun matrix(rows: Int, cols: Int, operand: Int): DenseMatrix =
        DenseMatrix.wrap(rows, cols, vector(entryCount(rows, cols), operand))

    fun triangular(order: Int, operand: Int, lower: Boolean): DenseMatrix {
        val matrix = matrix(order, order, operand)
        for (j in 0 until order) {
            for (i in 0 until order) {
                if ((lower && i < j) || (!lower && i > j)) {
                    matrix[i, j] = 0.0
                } else if (i != j) {
                    // Bound the off-diagonal row norm even with an implicit unit diagonal. Otherwise large
                    // solves amplify legal accumulation differences beyond the reference comparison's bound.
                    matrix[i, j] /= 2.0 * maxOf(1, order)
                }
            }
        }
        for (i in 0 until order) matrix[i, i] = 2.0 + kotlin.math.abs(matrix[i, i])
        return matrix
    }
}

/** SplitMix finalizer for the deterministic fixture stream. */
private fun mix(input: Long): Long {
    var z = input
    z = (z xor (z ushr 30)) * -4658895280553007687L
    z = (z xor (z ushr 27)) * -7723592293110705685L
    return z xor (z ushr 31)
}

internal fun digest(values: DoubleArray): String {
    var hash = -3750763034362895579L
    for (value in values) {
        var bits = value.toBits()
        repeat(8) {
            hash = (hash xor (bits and 0xffL)) * 1099511628211L
            bits = bits ushr 8
        }
    }
    return hash.toULong().toString(16).padStart(16, '0')
}
