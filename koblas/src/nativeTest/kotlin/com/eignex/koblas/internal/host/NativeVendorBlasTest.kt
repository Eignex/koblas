@file:OptIn(kotlin.native.concurrent.ObsoleteWorkersApi::class)
// The backtick test name exemption excludes nativeTest.
@file:Suppress("FunctionNaming")

package com.eignex.koblas.internal.host

import com.eignex.koblas.*
import com.eignex.koblas.dense.ReferenceBlas
import com.eignex.koblas.internal.engine.EngineImplementation
import kotlin.native.concurrent.TransferMode
import kotlin.native.concurrent.Worker
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/** Check host eligibility so portable fallback cannot mask missing vendor coverage. */
class NativeVendorBlasTest {
    private class Task(val a: DenseMatrix, val b: DenseMatrix, val beta: Double)

    private fun assertHostEligible(rows: Int, columns: Int, depth: Int, what: String) {
        if (automatic.host == null) {
            println(
                "SKIPPED: no host binding; $what exercised portable scheduling",
            )
        } else {
            assertTrue(automatic.wholeCallFor(EngineImplementation.Gemm, rows, columns, depth) != null, what)
        }
    }

    /** Distinct beta values identify results from each worker. */
    @Test
    fun `concurrent dense calls over shared inputs give each caller the answer it would get alone`() {
        val rng = Random(31)
        val a = randomMatrix(ORDER, DEPTH, rng)
        val b = randomMatrix(DEPTH, ORDER, rng)
        val untouched = a.values.copyOf() to b.values.copyOf()
        assertHostEligible(ORDER, ORDER, DEPTH, "the concurrent product")

        val futures = (0 until WORKERS).map { index ->
            val worker = Worker.start()
            worker to worker.execute(TransferMode.SAFE, { Task(a, b, betaFor(index)) }) { task ->
                val destination = DenseMatrix.wrap(
                    task.a.rows,
                    task.b.cols,
                    DoubleArray(task.a.rows * task.b.cols) { 1.0 },
                )
                repeat(REPEATS) {
                    destination.values.fill(1.0)
                    automatic.gemm(1.0, task.a, false, task.b, false, task.beta, destination)
                }
                task.beta to destination.values
            }
        }

        for ((worker, future) in futures) {
            val (beta, actual) = future.result
            val expected = DenseMatrix.wrap(ORDER, ORDER, DoubleArray(ORDER * ORDER) { 1.0 })
            ReferenceBlas.gemm(1.0, a, false, b, false, beta, expected)
            assertClose(expected.values, actual, "concurrent gemm beta=$beta", TOLERANCE)
            worker.requestTermination().result
        }
        assertContentEquals(untouched.first, a.values, "a shared operand was written")
        assertContentEquals(untouched.second, b.values, "a shared operand was written")
    }

    /** Workers share the same matrix for both operands. */
    @Test
    fun `concurrent square calls keep their own results`() {
        val rng = Random(32)
        val square = wellConditioned(ORDER, rng)
        val expected = DenseMatrix.zero(ORDER, ORDER)
        ReferenceBlas.gemm(1.0, square, false, square, false, 0.0, expected)
        assertHostEligible(ORDER, ORDER, ORDER, "the concurrent square product")

        val futures = (0 until WORKERS).map {
            val worker = Worker.start()
            worker to worker.execute(TransferMode.SAFE, { square }) { operand ->
                val result = DenseMatrix.zero(ORDER, ORDER)
                repeat(REPEATS) {
                    automatic.gemm(1.0, operand, false, operand, false, 0.0, result)
                }
                result.values
            }
        }

        for ((worker, future) in futures) {
            assertClose(expected.values, future.result, "concurrent square gemm", TOLERANCE)
            worker.requestTermination().result
        }
    }

    /** Accelerate has no thread-count query. */
    @Test
    fun `the automatic engine runs on a library held to one compute thread`() {
        val host = automatic.host
            ?: return println("SKIPPED: no host binding; thread configuration was not verified")
        assertEquals(
            if (host.vendor == Vendor.Accelerate) {
                ThreadEvidence.Unconfirmed
            } else {
                ThreadEvidence.Confirmed
            },
            host.threadEvidence,
            "${host.vendor.vendorName} was not held to one compute thread",
        )
    }

    /** Reject both positive and negative overruns before passing a pointer to BLAS. */
    @Test
    fun `a library binding refuses a level one window outside its array`() {
        val host = automatic.host
            ?: return println("SKIPPED: no host binding; level one windows were not checked")
        for ((offset, stride) in listOf(1 to 1, 1 to -2)) {
            val inside = DoubleArray(3)
            val outside = DoubleArray(3)

            assertFailsWith<IllegalArgumentException>("dot offset=$offset stride=$stride") {
                host.dot(outside, offset, inside, 0, 3, stride, 1)
            }
            assertFailsWith<IllegalArgumentException>("axpy offset=$offset stride=$stride") {
                host.axpy(inside, 0, 1.0, outside, offset, 3, 1, stride)
            }
            assertFailsWith<IllegalArgumentException>("nrm2 offset=$offset stride=$stride") {
                host.nrm2(outside, offset, 3, stride)
            }
        }
    }

    private fun betaFor(index: Int): Double = 0.5 + index

    private companion object {
        const val WORKERS = 8
        const val REPEATS = 50

        const val ORDER = 24
        const val DEPTH = 16

        const val TOLERANCE = 1e-9

        val automatic: KoblasEngine = KoblasEngine.select("auto")
    }
}
