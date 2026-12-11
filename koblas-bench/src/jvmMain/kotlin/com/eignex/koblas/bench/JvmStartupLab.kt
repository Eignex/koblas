package com.eignex.koblas.bench

import com.eignex.koblas.DenseVector
import com.eignex.koblas.KoblasEngine
import com.eignex.koblas.SparseVector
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
import java.nio.file.Files
import java.nio.file.Path

/** Cold JVM processes with the owned engine selected by the normal launch path. */
public object JvmStartupLab : BenchSuite {
    @JvmStatic
    public fun main(args: Array<String>): Unit = BenchCli.execute(this, args)

    override fun describe(): BenchDescriptor = BenchDescriptor("koblas-jvm-startup", "Cold owned JVM operations")

    override fun plan(request: BenchRequest): List<BenchCase> {
        require(request.parameters.keys.all { it == "class-init" || it == "forks" || it == "workloads" })
        val forks = request.parameters["forks"]?.toInt() ?: 5
        val classInit = request.parameters["class-init"]?.toBooleanStrict() ?: false
        require(forks in 1..25)
        val known = listOf("sparse", "sparse-dense", "dense", "sparse-price")
        val workloads = request.parameters["workloads"]?.split(',') ?: known
        require(workloads.all { it in known } && workloads.distinct() == workloads)
        return workloads.map { workload ->
            BenchCase("owned-jvm/startup/$workload",
                mapOf("workload" to workload, "forks" to forks.toString(), "class-init" to classInit.toString()),
                BenchResources(memoryMiB = 1024, timeoutSeconds = 120))
        }
    }

    override fun run(case: BenchCase, context: BenchContext): BenchResult {
        val windows = System.getProperty("os.name").startsWith("Windows")
        val java = Path.of(System.getProperty("java.home"), "bin", if (windows) "java.exe" else "java")
        val workload = case.parameters.getValue("workload")
        val first = ArrayList<Long>()
        val sequence = ArrayList<Long>()
        val warm = ArrayList<Long>()
        val withClassInit = case.parameters.getValue("class-init").toBooleanStrict()
        repeat(case.parameters.getValue("forks").toInt()) { fork ->
            val log = "cold-$fork.txt"
            val options = if (withClassInit) {
                listOf("-Xlog:class+init=info:file=${context.outputDirectory.resolve("classes-$fork.log")}")
            } else emptyList()
            val exit = context.process(listOf(java.toString(), "--add-modules=jdk.incubator.vector",
                "-Xms128m", "-Xmx128m", "-XX:+UseSerialGC", "-Dkoblas.engine=owned") + options +
                listOf("-cp", System.getProperty("java.class.path"), JvmStartupProbe::class.java.name, workload), log)
            if (exit != 0) return BenchResult(case.id, BenchStatus.FAILED, artifacts = context.artifacts())
            val data = Files.readAllLines(context.outputDirectory.resolve(log)).single { it.startsWith("startup ") }
                .removePrefix("startup ").split(' ').map(String::toLong)
            first += data[0]
            sequence += data[1]
            warm += data[2]
        }
        fun metric(name: String, measurements: List<Long>): BenchMetric =
            BenchMetric(name, measurements.sorted()[measurements.size / 2].toDouble(), "ns", MetricDirection.LOWER)
        return BenchResult(case.id, BenchStatus.SUCCESS, artifacts = context.artifacts(), metrics = listOf(
            metric("first-operation", first), metric("cold-sequence", sequence), metric("warm-operation", warm),
        ))
    }
}

public object JvmStartupProbe {
    @JvmStatic
    public fun main(args: Array<String>) {
        val workload = args.single()
        val sparse = SparseVector.wrap(1024, IntArray(8) { it * 5 }, DoubleArray(8) { 2.0 })
        val sink = DoubleArray(1024)
        val destination = DenseVector.wrap(sink)
        val x = DenseVector.wrap(DoubleArray(4096) { (it % 29).toDouble() })
        val y = DenseVector.wrap(DoubleArray(4096) { (it % 13).toDouble() })
        val pricingColumn = SparseVector.wrap(4096, IntArray(512) { it * 3 },
            DoubleArray(512) { if (it % 2 == 0) 2.0 else -2.0 })
        val start = System.nanoTime()
        val engine = koblas
        val firstDot = if (workload == "dense") engine.dot(x, y) else {
            engine.axpy(0.5, sparse, destination)
            0.0
        }
        val afterFirst = System.nanoTime()
        val dense = when (workload) {
            "sparse-dense" -> engine.dot(x, y)
            "sparse-price" -> engine.dot(pricingColumn, y)
            else -> firstDot
        }
        val afterSequence = System.nanoTime()
        val expected = when (workload) {
            "sparse" -> 0.0
            "sparse-price" -> KoblasEngine.scalar.dot(pricingColumn, y)
            else -> KoblasEngine.scalar.dot(x, y)
        }
        check(dense == expected)
        if (workload != "dense") check(sink.indices.all { sink[it] == if (it % 5 == 0 && it <= 35) 1.0 else 0.0 })
        var checksum = 0.0
        val operations = 40_000
        fun repeatOperations() {
            repeat(operations) {
                when (workload) {
                    "sparse" -> engine.axpy(0.5, sparse, destination)
                    "sparse-price" -> checksum += engine.dot(pricingColumn, y)
                    else -> checksum += engine.dot(x, y)
                }
            }
        }
        repeatOperations()
        val warmStart = System.nanoTime()
        repeatOperations()
        val warmEnd = System.nanoTime()
        if (workload == "sparse") check(sink[0] == 1.0 + 2.0 * operations)
        else check(checksum == expected * (2 * operations))
        println("startup ${afterFirst - start} ${afterSequence - start} ${(warmEnd - warmStart) / operations}")
    }
}
