package com.eignex.koblas.bench

import com.eignex.koblas.DenseVector
import com.eignex.koblas.SparseMatrix
import com.eignex.koblas.internal.engine.hostPlatform
import com.eignex.koblas.koblas
import com.eignex.lab.bench.BenchCase
import com.eignex.lab.bench.BenchCli
import com.eignex.lab.bench.BenchContext
import com.eignex.lab.bench.BenchDescriptor
import com.eignex.lab.bench.BenchMetric
import com.eignex.lab.bench.BenchRequest
import com.eignex.lab.bench.BenchResources
import com.eignex.lab.bench.BenchResult
import com.eignex.lab.bench.BenchStatus
import com.eignex.lab.bench.BenchSuite
import com.eignex.lab.bench.MetricDirection
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put

/** Cold first-use measurements in the fresh Bench CLI process for each accepted case. */
public object OwnedStartupLabAdapter {
    /** Lab Bench protocol entry point. */
    @JvmStatic
    public fun main(args: Array<String>): Unit = BenchCli.execute(OwnedStartupSuite, args)
}

private object OwnedStartupSuite : BenchSuite {
    override fun describe() = BenchDescriptor("koblas-owned-startup", "Cold owned JVM engine")

    override fun plan(request: BenchRequest): List<BenchCase> {
        require(request.parameters.isEmpty())
        return listOf("cpu-facts", "sparse-dot", "dense-dot").map { operation ->
            BenchCase("owned-startup/$operation", mapOf("operation" to operation),
                resources = BenchResources(memoryMiB = 512, timeoutSeconds = 30))
        }
    }

    override fun run(case: BenchCase, context: BenchContext): BenchResult {
        System.setProperty("koblas.engine", "owned")
        val operation = case.parameters.getValue("operation")
        val measure = when (operation) {
            "cpu-facts" -> cpuFacts()
            "sparse-dot" -> sparseDot()
            "dense-dot" -> denseDot()
            else -> error("Unknown startup boundary $operation")
        }
        return BenchResult(case.id, BenchStatus.SUCCESS,
            metrics = listOf(BenchMetric("first_use_ns", measure.first.toDouble(), "ns", MetricDirection.LOWER)),
            details = buildJsonObject { put("observed", measure.second) })
    }

    private fun cpuFacts(): Pair<Long, String> {
        val started = System.nanoTime()
        val host = hostPlatform()
        return (System.nanoTime() - started) to host.toString()
    }

    private fun sparseDot(): Pair<Long, String> {
        val sparse = SparseMatrix.ofColumns(256, 1, listOf(listOf(17 to 3.0, 192 to -1.0))).columnView(0)
        val vector = DenseVector.wrap(DoubleArray(256) { it.toDouble() })
        val started = System.nanoTime()
        val value = koblas.dot(sparse, vector)
        val elapsed = System.nanoTime() - started
        check(value == -141.0 && koblas.vendor == null)
        return elapsed to "${koblas.name}:$value"
    }

    private fun denseDot(): Pair<Long, String> {
        val a = DenseVector.wrap(DoubleArray(256) { it.toDouble() })
        val b = DenseVector.wrap(DoubleArray(256) { 2.0 })
        val started = System.nanoTime()
        val value = koblas.dot(a, b)
        val elapsed = System.nanoTime() - started
        check(value == 65_280.0 && koblas.vendor == null)
        return elapsed to "${koblas.name}:$value"
    }
}
