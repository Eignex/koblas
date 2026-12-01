package com.eignex.koblas.bench

import com.eignex.koblas.*
import com.eignex.koblas.KoblasEngine
import com.eignex.koblas.internal.kernels.*

/**
 * One selected CSC column at offset three, either through the public vector operation on
 * [SparseMatrix.columnView] or through the selected engine's indexed kernel window. A `-raw` case and its
 * column case share support, coefficients and reset, so their difference is the cost of the public entry.
 */
internal fun sparseColumnWork(case: BenchCase, engine: KoblasEngine): CaseWork {
    val rows = case.dimension(0)
    val column = Fixtures.sparseVector(rows, case.option("density", "0.01").toDouble(), 1)
    val count = column.nnz
    val indices = intArrayOf(0, 0, 0) + column.copyIndices() + intArrayOf(0)
    val values = doubleArrayOf(Double.NaN, Double.NaN, Double.NaN) + column.values + doubleArrayOf(Double.NaN)
    val matrix = SparseMatrix.wrap(rows, 5, intArrayOf(0, 1, 2, 3, count + 3, count + 4), indices, values)
    val initial = Fixtures.vector(rows, 2)
    val dense = initial.copyOf()
    val vector = DenseVector.wrap(dense)
    val kernels = engine.kernels.indexedKernels
    val raw = case.operation.endsWith("-raw")
    val kind = case.operation.removeSuffix("-raw")
    val run = when (kind) {
        "spdot-column" -> if (raw) {
            BenchmarkOperation { kernels.dot(indices, 3, values, 3, count, dense) }
        } else {
            BenchmarkOperation { engine.dot(matrix.columnView(3), vector) }
        }

        "spaxpy-column" -> if (raw) {
            BenchmarkOperation {
                initial.copyInto(dense)
                kernels.axpy(indices, 3, values, 3, count, COLUMN_ALPHA, dense)
                dense[indices[3]]
            }
        } else {
            BenchmarkOperation {
                initial.copyInto(dense)
                engine.axpy(COLUMN_ALPHA, matrix.columnView(3), vector)
                dense[indices[3]]
            }
        }

        else -> if (raw) {
            BenchmarkOperation {
                initial.copyInto(dense)
                kernels.scatter(indices, 3, values, 3, count, dense)
                dense[indices[3]]
            }
        } else {
            BenchmarkOperation {
                initial.copyInto(dense)
                engine.scatter(matrix.columnView(3), vector)
                dense[indices[3]]
            }
        }
    }
    val reference = KoblasEngine.scalar.kernels.indexedKernels
    if (kind == "spdot-column") {
        val expected = reference.dot(indices, 3, values, 3, count, initial)
        DenseReference.check(doubleArrayOf(expected), doubleArrayOf(run()), case.id)
        return engineWork(engine, case.operation, "arithmetic", run)
    }
    val expected = initial.copyOf()
    if (kind == "spaxpy-column") {
        reference.axpy(indices, 3, values, 3, count, COLUMN_ALPHA, expected)
    } else {
        reference.scatter(indices, 3, values, 3, count, expected)
    }
    run()
    DenseReference.check(expected, dense, case.id)
    return engineWork(engine, case.operation, "reset-and-arithmetic", run, dense)
}

private const val COLUMN_ALPHA = 0.875
