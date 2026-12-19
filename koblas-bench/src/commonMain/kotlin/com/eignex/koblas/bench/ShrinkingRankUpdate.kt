package com.eignex.koblas.bench

import com.eignex.koblas.*
import com.eignex.koblas.internal.kernels.*

/** Reused, disjoint inputs for a sequence of rank updates with successively shorter trailing supports. */
internal class ShrinkingRankUpdate(val order: Int) {
    val matrix: DenseMatrix = Fixtures.matrix(order, order, 1).also { a ->
        // The primary order-six fixture has thirty-one nonzeros, matching the measured basis density.
        for (j in 1 until order) a[0, j] = 0.0
    }
    private val initial = matrix.values.copyOf()
    val x: Array<DoubleArray> = Array(order - 1) { step ->
        DoubleArray(order) { i ->
            if (i <= step) 0.0 else (if (i % 2 == 0) -1.0 else 1.0) * (i % 7 + 1) / 16.0
        }
    }
    val y: Array<DoubleArray> = Array(order - 1) { step ->
        DoubleArray(order) { j ->
            if (j <= step) 0.0 else (if (j % 3 == 0) -1.0 else 1.0) * (j % 5 + 1) / 16.0
        }
    }

    /** Restores the initial matrix outside timing, after checking the entire update sequence. */
    fun verify(what: String, run: BenchmarkOperation) {
        var expected = initial.copyOf()
        for (step in x.indices) {
            expected = DenseReference.ger(-1.0, x[step], y[step], DenseMatrix.wrap(order, order, expected))
        }
        initial.copyInto(matrix.values)
        run()
        DenseReference.check(expected, matrix.values, what)
        initial.copyInto(matrix.values)
    }
}

/** Full-buffer GER batches and safe windows. */
internal fun shrinkingRankUpdateWork(case: BenchCase, engine: KoblasEngine): CaseWork {
    val fixture = ShrinkingRankUpdate(case.dimension(0))
    val n = fixture.order
    val publicWindows = case.operation == "ger-window-shrinking"
    val run: BenchmarkOperation = if (publicWindows) {
        BenchmarkOperation {
            for (step in fixture.x.indices) {
                val start = step + 1
                val extent = n - start
                engine.ger(
                    extent, extent, -1.0, fixture.x[step], fixture.y[step], fixture.matrix.values,
                    xOffset = start, yOffset = start, aOffset = start + start * n, lda = n,
                )
            }
            fixture.matrix.values.last()
        }
    } else {
        val x = fixture.x.map { DenseVector.wrap(it) }
        val y = fixture.y.map { DenseVector.wrap(it) }
        val full = BenchmarkOperation {
            for (step in x.indices) engine.ger(-1.0, x[step], y[step], fixture.matrix)
            fixture.matrix.values.last()
        }
        full
    }
    fixture.verify(case.id, run)
    return engineWork(engine, case.operation, "arithmetic", run, fixture.matrix.values)
}
