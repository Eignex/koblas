package com.eignex.koblas.bench

import org.openjdk.jmh.runner.Runner
import org.openjdk.jmh.runner.options.OptionsBuilder
import org.openjdk.jmh.runner.options.TimeValue
import org.openjdk.jmh.util.Version
import java.util.concurrent.TimeUnit

/** Primitive callback shared with the Java JMH entry point. */
public class JvmCaseWork internal constructor(private val delegate: CaseWork) {
    /** Execute the prepared operation. */
    public fun run(): Double = delegate.run()

    /** The comparison category published for this work. */
    internal val comparisonKind: String get() = delegate.comparisonKind

    /** The attribution a timed row must carry. */
    internal val kernel: String? get() = delegate.kernel
}

/** Rebuild the selected workload in the measured JVM. */
public object JvmBenchmarkBridge {
    /** Resolve the exact mode and validate the workload before measurement. */
    @JvmStatic
    public fun create(mode: String, caseId: String): JvmCaseWork {
        val case = Cases.parse(caseId).single()
        val vendorMode = vendorForRuntime(mode, JVM_VENDOR_PREFIX) != null
        require(mode in JVM_ENGINE_MODES || vendorMode) { "JMH supports only JVM benchmark modes" }
        val arm = benchmarkArm(case, benchmarkEngine(mode).first, vendorMode)
        // A rejection after admission means the route changed between the scan and the fork.
        return JvmCaseWork(arm.work ?: error("arm declined $caseId in the measured fork: ${arm.reason}"))
    }
}

/** Run a single lab arm with fresh JMH forks and keep each measurement iteration. */
public fun main(args: Array<String>) {
    val settings = runnerSettings(args)
    require(settings.jvm)
    measure(settings, "jmh-average-time/${Version.getPlainVersion()}") {
        val options = OptionsBuilder()
            .include("^${Regex.escape(KoblasJmhBenchmark::class.java.name)}\\.run$")
            .param("benchmarkMode", settings.mode)
            .param("caseId", settings.case.id)
            .warmupIterations(settings.warmups)
            .warmupTime(TimeValue(settings.targetNanos, TimeUnit.NANOSECONDS))
            .measurementIterations(settings.samples)
            .measurementTime(TimeValue(settings.targetNanos, TimeUnit.NANOSECONDS))
            .forks(settings.forks)
            .threads(1)
            .shouldFailOnError(true)
            .build()
        val forks = Runner(options).runSingle().benchmarkResults
        require(forks.size == settings.forks)
        forks.flatMap { fork ->
            require(fork.iterationResults.size == settings.samples)
            fork.iterationResults.map { iteration ->
                require(iteration.metadata.measuredOps > 0)
                iteration.primaryResult.score
            }
        }
    }
}
