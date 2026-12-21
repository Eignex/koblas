package com.eignex.koblas.bench

import com.eignex.koblas.KoblasEngine

internal class CaseWork(
    val timingMode: String,
    val run: BenchmarkOperation,
    val result: DoubleArray? = null,
)

/** Check the timed operation against the entire reference destination before returning it to the runner. */
internal fun level23(
    case: BenchCase,
    expected: DoubleArray,
    actual: DoubleArray,
    run: BenchmarkOperation,
): CaseWork {
    run()
    DenseReference.check(expected, actual, case.id)
    return CaseWork(timing(case), run)
}

@Suppress("LongMethod", "CyclomaticComplexMethod") // one branch per benchmarked operation
internal fun denseWork(case: BenchCase, engine: KoblasEngine): CaseWork {
    val d = case.dimensions
    val alpha = 0.875
    val beta = -0.25
    return when (case.operation) {
        "axpy-unit" -> {
            val length = d[0]
            val fixture = UnitAxpy(length)
            val x = fixture.x
            val y = fixture.y
            val run = BenchmarkOperation {
                engine.vectors.axpy(y, 0, 1.0, x, 0, length)
                y[0]
            }
            fixture.verify(case.id, run)
            CaseWork("arithmetic", run, y)
        }
        "gemv" -> {
            val m = d[0]
            val n = d[1]
            val trans = case.flag("transA")
            val a = Fixtures.matrix(if (trans) n else m, if (trans) m else n, 1)
            val x = Fixtures.vector(n, 2)
            val y0 = Fixtures.vector(m, 3)
            val y = y0.copyOf()
            val resets = resets(case)
            val expected = DenseReference.gemv(alpha, a, trans, x, beta, y0)
            val run = if (resets) {
                BenchmarkOperation {
                    y0.copyInto(y)
                    engine.gemv(a.rows, a.cols, alpha, a.values, x, beta, y, trans)
                    y[0]
                }
            } else {
                BenchmarkOperation {
                    engine.gemv(a.rows, a.cols, alpha, a.values, x, beta, y, trans)
                    y[0]
                }
            }
            level23(case, expected, y, run)
        }
        "symv" -> {
            val n = d[0]
            val lower = case.option("uplo", "L") == "L"
            val a = Fixtures.matrix(n, n, 1)
            val x = Fixtures.vector(n, 2)
            val y0 = Fixtures.vector(n, 3)
            val y = y0.copyOf()
            val resets = resets(case)
            val expected = DenseReference.symv(alpha, a, lower, x, beta, y0)
            val run = if (resets) {
                BenchmarkOperation {
                    y0.copyInto(y)
                    engine.symv(n, alpha, a.values, x, beta, y, lower)
                    y[0]
                }
            } else {
                BenchmarkOperation {
                    engine.symv(n, alpha, a.values, x, beta, y, lower)
                    y[0]
                }
            }
            level23(case, expected, y, run)
        }
        "ger", "syr", "syr2" -> rankUpdateWork(case, engine)
        "ger-shrinking", "ger-window-shrinking" -> shrinkingRankUpdateWork(case, engine)
        "trsv", "trmv" -> triangularVectorWork(case, engine)
        "gemm" -> gemmWork(case, engine)
        "symm" -> {
            val m = d[0]
            val n = d[1]
            val right = case.option("side", "L") == "R"
            val lower = case.option("uplo", "L") == "L"
            val a = Fixtures.matrix(if (right) n else m, if (right) n else m, 1)
            val b = Fixtures.matrix(m, n, 2)
            val c0 = Fixtures.matrix(m, n, 3)
            val c = c0.values.copyOf()
            val expected = DenseReference.symm(alpha, a, lower, right, b, beta, c0)
            level23(case, expected, c) {
                c0.values.copyInto(c)
                engine.symm(m, n, alpha, a.values, b.values, beta, c, lower, right)
                c[0]
            }
        }
        "gemmt" -> {
            val n = d[0]
            val k = d[1]
            val ta = case.flag("transA")
            val tb = case.flag("transB")
            val lower = case.option("uplo", "L") == "L"
            val a = Fixtures.matrix(if (ta) k else n, if (ta) n else k, 1)
            val b = Fixtures.matrix(if (tb) n else k, if (tb) k else n, 2)
            val c0 = Fixtures.matrix(n, n, 3)
            val c = c0.values.copyOf()
            val expected = DenseReference.gemmt(alpha, a, ta, b, tb, beta, c0, lower)
            level23(case, expected, c) {
                c0.values.copyInto(c)
                engine.gemmt(n, k, alpha, a.values, ta, b.values, tb, beta, c, lower)
                c[0]
            }
        }
        "syrk", "syr2k" -> {
            val n = d[0]
            val k = d[1]
            val trans = case.flag("transA")
            val lower = case.option("uplo", "L") == "L"
            val a = Fixtures.matrix(if (trans) k else n, if (trans) n else k, 1)
            val b = Fixtures.matrix(a.rows, a.cols, 2)
            val c0 = Fixtures.matrix(n, n, 3)
            val c = c0.values.copyOf()
            val single = case.operation == "syrk"
            val expected = DenseReference.syrk(alpha, a, b, trans, beta, c0, lower, doubled = !single)
            level23(case, expected, c) {
                c0.values.copyInto(c)
                if (single) engine.syrk(n, k, alpha, a.values, trans, beta, c, lower)
                else engine.syr2k(n, k, alpha, a.values, b.values, trans, beta, c, lower)
                c[0]
            }
        }
        "trsm", "trmm" -> triangularMatrixWork(case, engine)
        else -> {
            check(case.implementation?.vector == true) { "No dense engine workload for ${case.id}" }
            vectorWork(case, engine)
        }
    }
}

/** One logical vector workload for contiguous and strided storage on every provider. */
private fun vectorWork(case: BenchCase, engine: KoblasEngine): CaseWork {
    val size = case.dimension(0)
    val stride = case.stride
    val borrowed = "stride" in case.options
    val span = if (borrowed) {
        val padded = (size - 1L) * kotlin.math.abs(stride.toLong()) + 3
        require(padded <= Int.MAX_VALUE) { "${case.id} needs $padded entries, more than one array can hold" }
        padded.toInt()
    } else size
    val origin = if (stride < 0) span - 2 else if (borrowed) 1 else 0
    fun operand(seed: Int): DenseVector {
        val values = Fixtures.vector(size, seed)
        if (!borrowed) return DenseVector(values)
        val result = DenseVector(DoubleArray(span) { -77.0 }, origin, size, stride)
        values.forEachIndexed { i, value -> result[i] = value }
        return result
    }
    val x = operand(1)
    val y = operand(2)
    val initialX = x.values.copyOf()
    val initialY = y.values.copyOf()
    val mutation = case.operation in setOf("axpy", "scal", "swap", "rot")
    val reset = mutation && case.option("timing", "reset-and-arithmetic") != "arithmetic"
    val timing = if (reset) "reset-and-arithmetic" else "arithmetic"
    fun arithmetic(provider: KoblasEngine, a: DenseVector, b: DenseVector): BenchmarkOperation {
        val kernels = provider.vectors
        var alpha = 0.875
        val apply: BenchmarkOperation = when (case.operation) {
            "dot" -> BenchmarkOperation {
                kernels.dot(a.values, a.offset, b.values, b.offset, size, a.stride, b.stride)
            }
            "nrm2" -> BenchmarkOperation { kernels.nrm2(a.values, a.offset, size, a.stride) }
            "asum" -> BenchmarkOperation { kernels.asum(a.values, a.offset, size, a.stride) }
            "iamax" -> BenchmarkOperation { kernels.iamax(a.values, a.offset, a.size, a.stride).toDouble() }
            "copy" -> BenchmarkOperation {
                kernels.copy(a.values, a.offset, b.values, b.offset, size, a.stride, b.stride)
                b[0]
            }
            "axpy" -> BenchmarkOperation {
                if (!reset) alpha = -alpha
                kernels.axpy(b.values, b.offset, alpha, a.values, a.offset, size, b.stride, a.stride)
                b[0]
            }
            "scal" -> BenchmarkOperation {
                kernels.scale(a.values, a.offset, if (reset) 0.875 else -1.0, a.size, a.stride)
                a[0] +
                    a[size - 1]
            }
            "swap" -> BenchmarkOperation {
                kernels.swap(a.values, a.offset, b.values, b.offset, a.size, a.stride, b.stride)
                a[0] +
                    b[0]
            }
            "rot" -> BenchmarkOperation {
                kernels.rot(a.values, a.offset, b.values, b.offset, a.size, 0.8, 0.6, a.stride, b.stride)
                a[0] +
                    b[0]
            }
            else -> error("No vector workload for ${case.id}")
        }
        if (!reset) return apply
        return BenchmarkOperation {
            initialX.copyInto(a.values)
            initialY.copyInto(b.values)
            apply()
        }
    }
    val referenceX = operand(1)
    val referenceY = operand(2)
    val expected = arithmetic(KoblasEngine.scalar, referenceX, referenceY)()
    val actual = arithmetic(engine, x, y)()
    DenseReference.check(doubleArrayOf(expected), doubleArrayOf(actual), case.id)
    DenseReference.check(referenceX.values, x.values, "${case.id} source backing storage")
    DenseReference.check(referenceY.values, y.values, "${case.id} destination backing storage")
    initialX.copyInto(x.values)
    initialY.copyInto(y.values)
    val result = if (case.operation in setOf("copy", "axpy", "swap", "rot")) y.values else x.values
    return CaseWork(timing, arithmetic(engine, x, y), result)
}

private fun rankUpdateWork(case: BenchCase, engine: KoblasEngine): CaseWork {
    val alpha = 0.875
    val lower = case.option("uplo", "L") == "L"
    val rows = case.dimension(0)
    val cols = if (case.operation == "ger") case.dimension(1) else rows
    val original = Fixtures.matrix(rows, cols, 1)
    val target = original.values.copyOf()
    val x = Fixtures.vector(rows, 2)
    val y = Fixtures.vector(cols, 3)
    val operation = case.operation
    fun apply(scale: Double) = when (operation) {
        "ger" -> engine.ger(rows, cols, scale, x, y, target)
        "syr" -> engine.syr(rows, scale, x, target, lower)
        else -> engine.syr2(rows, scale, x, y, target, lower)
    }
    val expected = when (operation) {
        "ger" -> DenseReference.ger(alpha, x, y, original)
        "syr" -> DenseReference.syr(alpha, x, original, lower)
        else -> DenseReference.syr2(alpha, x, y, original, lower)
    }
    apply(alpha)
    DenseReference.check(expected, target, case.id)
    original.values.copyInto(target)
    val resets = resets(case)
    // Without the reset, alternating the sign returns the matrix close to where it started.
    var signed = -alpha
    val run = BenchmarkOperation {
        if (resets) original.values.copyInto(target) else signed = -signed
        apply(if (resets) alpha else signed)
        target[0]
    }
    return CaseWork(timing(case), run)
}

private fun triangularVectorWork(case: BenchCase, engine: KoblasEngine): CaseWork {
    val n = case.dimension(0)
    val lower = case.option("uplo", "L") == "L"
    val trans = case.flag("transA")
    val unit = case.option("diag", "N") == "U"
    val a = Fixtures.triangular(n, 1, lower)
    val x0 = Fixtures.vector(n, 2)
    val x = x0.copyOf()
    val solve = case.operation == "trsv"
    val expected = if (solve) {
        DenseReference.trsv(a, x0, lower, trans, unit)
    } else {
        DenseReference.trmv(a, x0, lower, trans, unit)
    }
    return level23(case, expected, x) {
        x0.copyInto(x)
        if (solve) engine.trsv(n, a.values, x, lower, trans, unit)
        else engine.trmv(n, a.values, x, lower, trans, unit)
        x[0]
    }
}

private fun gemmWork(case: BenchCase, engine: KoblasEngine): CaseWork {
    if (case.options["layout"] == "borrowed") return borrowedProductWork(case, engine)
    val (m, n, k) = case.dimensions
    val ta = case.flag("transA")
    val tb = case.flag("transB")
    val alpha = 0.875
    val beta = -0.25
    val a = Fixtures.matrix(if (ta) k else m, if (ta) m else k, 1)
    val b = Fixtures.matrix(if (tb) n else k, if (tb) k else n, 2)
    val original = Fixtures.matrix(m, n, 3)
    val c = original.values.copyOf()
    val expected = DenseReference.gemm(alpha, a, ta, b, tb, beta, original)
    return level23(case, expected, c) {
        original.values.copyInto(c)
        engine.gemm(m, n, k, alpha, a.values, ta, b.values, tb, beta, c)
        c[0]
    }
}

private fun triangularMatrixWork(case: BenchCase, engine: KoblasEngine): CaseWork {
    val (m, n) = case.dimensions
    val right = case.option("side", "L") == "R"
    val lower = case.option("uplo", "L") == "L"
    val trans = case.flag("transA")
    val unit = case.option("diag", "N") == "U"
    val order = if (right) n else m
    val alpha = 0.875
    val triangle = Fixtures.triangular(order, 1, lower)
    val original = Fixtures.matrix(m, n, 2)
    val b = original.values.copyOf()
    val solve = case.operation == "trsm"
    val expected = if (solve) {
        DenseReference.trsm(triangle, original, lower, trans, unit, right, alpha)
    } else {
        DenseReference.trmm(triangle, original, lower, trans, unit, right, alpha)
    }
    return level23(case, expected, b) {
        original.values.copyInto(b)
        if (solve) engine.trsm(m, n, triangle.values, b, lower, trans, unit, right, alpha)
        else engine.trmm(m, n, triangle.values, b, lower, trans, unit, right, alpha)
        b[0]
    }
}

/**
 * The timing a case asked for. Its arithmetic form leaves the reset out of the timed work, which an operation
 * offers where repeating it keeps the destination's magnitudes normal, as a nonzero beta below one does.
 */
internal fun timing(case: BenchCase): String = case.option("timing", "reset-and-arithmetic")

/** Whether each timed call first restores its destination, read once so the timed work does not parse the case. */
internal fun resets(case: BenchCase): Boolean = timing(case) != "arithmetic"
