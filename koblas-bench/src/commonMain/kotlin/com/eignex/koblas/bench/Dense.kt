package com.eignex.koblas.bench

import com.eignex.koblas.KoblasEngine
import kotlin.math.abs

/** A primitive result keeps timed callbacks from boxing when a compiler leaves them outlined. */
internal fun interface BenchmarkOperation {
    operator fun invoke(): Double
}

internal class CaseWork(
    val timingMode: String,
    val run: BenchmarkOperation,
)

private val nonMutatingVectorOps = setOf("dot", "nrm2", "asum", "iamax", "copy")
private const val ALPHA = 0.875
private const val BETA = -0.25
private const val PADDING_SENTINEL = -77.0

/** Timing boundary reported for [case], determined solely by whether the workload resets its destination. */
internal fun timingMode(case: BenchCase): String =
    if (case.operation in nonMutatingVectorOps) "arithmetic" else "reset-and-arithmetic"

/** Check the timed Level 2/3 operation against [KoblasEngine.scalar] before returning it to the runner. */
private inline fun verifiedLevel23(
    case: BenchCase,
    engine: KoblasEngine,
    initial: DoubleArray,
    resultIndex: Int = 0,
    crossinline apply: (KoblasEngine, DoubleArray) -> Unit,
): CaseWork {
    val actual = initial.copyOf()
    apply(engine, actual)
    if (engine !== KoblasEngine.scalar) {
        val expected = initial.copyOf()
        apply(KoblasEngine.scalar, expected)
        checkClose(expected, actual, case.id)
    } else {
        check(actual.all(Double::isFinite)) { "${case.id} produced non-finite output" }
    }
    return CaseWork("reset-and-arithmetic") {
        initial.copyInto(actual)
        apply(engine, actual)
        actual[resultIndex]
    }
}

@Suppress("LongMethod", "CyclomaticComplexMethod") // one branch per benchmarked BLAS operation
internal fun denseWork(case: BenchCase, engine: KoblasEngine): CaseWork {
    if (case.implementation.vector) return vectorWork(case, engine)
    val d = case.dimensions
    return when (case.operation) {
        "gemv" -> {
            val m = d[0]
            val n = d[1]
            val trans = case.flag("transA")
            val aRows = if (trans) n else m
            val aCols = if (trans) m else n
            val a = Fixtures.matrix(aRows, aCols, 1)
            val x = Fixtures.vector(n, 2)
            val y0 = Fixtures.vector(m, 3)
            verifiedLevel23(case, engine, y0) { provider, y ->
                provider.gemv(aRows, aCols, ALPHA, a, x, BETA, y, trans)
            }
        }
        "symv" -> {
            val n = d[0]
            val lower = case.option("uplo", "L") == "L"
            val a = Fixtures.matrix(n, n, 1)
            val x = Fixtures.vector(n, 2)
            val y0 = Fixtures.vector(n, 3)
            verifiedLevel23(case, engine, y0) { provider, y ->
                provider.symv(n, ALPHA, a, x, BETA, y, lower)
            }
        }
        "ger", "syr", "syr2" -> rankUpdateWork(case, engine)
        "trsv", "trmv" -> triangularVectorWork(case, engine)
        "gemm" -> gemmWork(case, engine)
        "symm" -> {
            val (m, n) = d
            val right = case.option("side", "L") == "R"
            val lower = case.option("uplo", "L") == "L"
            val aOrder = if (right) n else m
            val a = Fixtures.matrix(aOrder, aOrder, 1)
            val b = Fixtures.matrix(m, n, 2)
            val c0 = Fixtures.matrix(m, n, 3)
            verifiedLevel23(case, engine, c0) { provider, c ->
                provider.symm(m, n, ALPHA, a, b, BETA, c, lower, right)
            }
        }
        "gemmt" -> {
            val (n, k) = d
            val ta = case.flag("transA")
            val tb = case.flag("transB")
            val lower = case.option("uplo", "L") == "L"
            val a = Fixtures.matrix(if (ta) k else n, if (ta) n else k, 1)
            val b = Fixtures.matrix(if (tb) n else k, if (tb) k else n, 2)
            val c0 = Fixtures.matrix(n, n, 3)
            verifiedLevel23(case, engine, c0) { provider, c ->
                provider.gemmt(n, k, ALPHA, a, ta, b, tb, BETA, c, lower)
            }
        }
        "syrk", "syr2k" -> {
            val (n, k) = d
            val trans = case.flag("transA")
            val lower = case.option("uplo", "L") == "L"
            val a = Fixtures.matrix(if (trans) k else n, if (trans) n else k, 1)
            val b = Fixtures.matrix(if (trans) k else n, if (trans) n else k, 2)
            val c0 = Fixtures.matrix(n, n, 3)
            val single = case.operation == "syrk"
            verifiedLevel23(case, engine, c0) { provider, c ->
                if (single) provider.syrk(n, k, ALPHA, a, trans, BETA, c, lower)
                else provider.syr2k(n, k, ALPHA, a, b, trans, BETA, c, lower)
            }
        }
        "trsm", "trmm" -> triangularMatrixWork(case, engine)
        else -> error("No dense engine workload for ${case.id}")
    }
}

private class StridedVector(
    val values: DoubleArray,
    val offset: Int = 0,
    val stride: Int = 1,
) {
    operator fun get(i: Int): Double = values[offset + i * stride]
    operator fun set(i: Int, value: Double) {
        values[offset + i * stride] = value
    }
}

/** One logical vector workload for contiguous and strided storage on every provider. */
private fun vectorWork(case: BenchCase, engine: KoblasEngine): CaseWork {
    val size = case.dimension(0)
    val stride = case.stride
    val borrowed = "stride" in case.options
    val span = if (borrowed) {
        val padded = (size - 1L) * abs(stride.toLong()) + 3
        require(padded <= Int.MAX_VALUE) { "${case.id} needs $padded entries, more than one array can hold" }
        padded.toInt()
    } else {
        size
    }
    val origin = if (stride < 0) span - 2 else if (borrowed) 1 else 0
    fun operand(seed: Int): StridedVector {
        val values = Fixtures.vector(size, seed)
        if (!borrowed) return StridedVector(values)
        val result = StridedVector(DoubleArray(span) { PADDING_SENTINEL }, origin, stride)
        values.forEachIndexed { i, value -> result[i] = value }
        return result
    }
    val x = operand(1)
    val y = operand(2)
    val initialX = x.values.copyOf()
    val initialY = y.values.copyOf()
    val reset = case.operation !in nonMutatingVectorOps
    fun arithmetic(provider: KoblasEngine, a: StridedVector, b: StridedVector): BenchmarkOperation {
        val kernels = provider.vectors
        val apply = when (case.operation) {
            "dot" -> BenchmarkOperation {
                kernels.dot(a.values, a.offset, b.values, b.offset, size, a.stride, b.stride)
            }
            "nrm2" -> BenchmarkOperation { kernels.nrm2(a.values, a.offset, size, a.stride) }
            "asum" -> BenchmarkOperation { kernels.asum(a.values, a.offset, size, a.stride) }
            "iamax" -> BenchmarkOperation { kernels.iamax(a.values, a.offset, size, a.stride).toDouble() }
            "copy" -> BenchmarkOperation {
                kernels.copy(a.values, a.offset, b.values, b.offset, size, a.stride, b.stride)
                b[0]
            }
            "axpy" -> BenchmarkOperation {
                kernels.axpy(b.values, b.offset, ALPHA, a.values, a.offset, size, b.stride, a.stride)
                b[0]
            }
            "scal" -> BenchmarkOperation {
                kernels.scale(a.values, a.offset, ALPHA, size, a.stride)
                a[0] + a[size - 1]
            }
            "swap" -> BenchmarkOperation {
                kernels.swap(a.values, a.offset, b.values, b.offset, size, a.stride, b.stride)
                a[0] + b[0]
            }
            "rot" -> BenchmarkOperation {
                kernels.rot(a.values, a.offset, b.values, b.offset, size, 0.8, 0.6, a.stride, b.stride)
                a[0] + b[0]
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
    checkClose(doubleArrayOf(expected), doubleArrayOf(actual), case.id)
    checkClose(referenceX.values, x.values, "${case.id} source backing storage")
    checkClose(referenceY.values, y.values, "${case.id} destination backing storage")
    initialX.copyInto(x.values)
    initialY.copyInto(y.values)
    return CaseWork(timingMode(case), arithmetic(engine, x, y))
}

private fun rankUpdateWork(case: BenchCase, engine: KoblasEngine): CaseWork {
    val lower = case.option("uplo", "L") == "L"
    val rows = case.dimension(0)
    val cols = if (case.operation == "ger") case.dimension(1) else rows
    val original = Fixtures.matrix(rows, cols, 1)
    val x = Fixtures.vector(rows, 2)
    val y = Fixtures.vector(cols, 3)
    return verifiedLevel23(case, engine, original) { provider, target ->
        when (case.operation) {
            "ger" -> provider.ger(rows, cols, ALPHA, x, y, target)
            "syr" -> provider.syr(rows, ALPHA, x, target, lower)
            else -> provider.syr2(rows, ALPHA, x, y, target, lower)
        }
    }
}

private fun triangularVectorWork(case: BenchCase, engine: KoblasEngine): CaseWork {
    val n = case.dimension(0)
    val lower = case.option("uplo", "L") == "L"
    val trans = case.flag("transA")
    val unit = case.option("diag", "N") == "U"
    val a = Fixtures.triangular(n, 1, lower)
    val x0 = Fixtures.vector(n, 2)
    val solve = case.operation == "trsv"
    return verifiedLevel23(case, engine, x0) { provider, x ->
        if (solve) provider.trsv(n, a, x, lower, trans, unit)
        else provider.trmv(n, a, x, lower, trans, unit)
    }
}

private class BorrowedMatrix(val values: DoubleArray, val offset: Int, val lda: Int)

private fun borrowMatrix(rows: Int, cols: Int, seed: Int): BorrowedMatrix {
    val source = Fixtures.matrix(rows, cols, seed)
    val parentRows = rows + 3
    val parentCols = cols + 2
    val parent = DoubleArray(entryCount(parentRows, parentCols)) { PADDING_SENTINEL }
    val offset = 1 + parentRows
    for (j in 0 until cols) {
        source.copyInto(parent, offset + j * parentRows, j * rows, (j + 1) * rows)
    }
    return BorrowedMatrix(parent, offset, parentRows)
}

private fun gemmWork(case: BenchCase, engine: KoblasEngine): CaseWork {
    val (m, n, k) = case.dimensions
    val ta = case.flag("transA")
    val tb = case.flag("transB")
    val aRows = if (ta) k else m
    val aCols = if (ta) m else k
    val bRows = if (tb) n else k
    val bCols = if (tb) k else n
    if (case.options["layout"] == "borrowed") {
        val a = borrowMatrix(aRows, aCols, 1)
        val b = borrowMatrix(bRows, bCols, 2)
        val c = borrowMatrix(m, n, 3)
        return verifiedLevel23(case, engine, c.values, resultIndex = c.offset) { provider, cValues ->
            provider.gemm(
                m, n, k, ALPHA, a.values, ta, b.values, tb, BETA, cValues,
                aOffset = a.offset, lda = a.lda, bOffset = b.offset, ldb = b.lda, cOffset = c.offset, ldc = c.lda,
            )
        }
    }
    val a = Fixtures.matrix(aRows, aCols, 1)
    val b = Fixtures.matrix(bRows, bCols, 2)
    val original = Fixtures.matrix(m, n, 3)
    return verifiedLevel23(case, engine, original) { provider, c ->
        provider.gemm(m, n, k, ALPHA, a, ta, b, tb, BETA, c)
    }
}

private fun triangularMatrixWork(case: BenchCase, engine: KoblasEngine): CaseWork {
    val (m, n) = case.dimensions
    val right = case.option("side", "L") == "R"
    val lower = case.option("uplo", "L") == "L"
    val trans = case.flag("transA")
    val unit = case.option("diag", "N") == "U"
    val order = if (right) n else m
    val triangle = Fixtures.triangular(order, 1, lower)
    val original = Fixtures.matrix(m, n, 2)
    val solve = case.operation == "trsm"
    return verifiedLevel23(case, engine, original) { provider, b ->
        if (solve) provider.trsm(m, n, triangle, b, lower, trans, unit, right, ALPHA)
        else provider.trmm(m, n, triangle, b, lower, trans, unit, right, ALPHA)
    }
}
