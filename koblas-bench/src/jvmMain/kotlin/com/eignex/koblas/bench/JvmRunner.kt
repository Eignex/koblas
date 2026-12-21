package com.eignex.koblas.bench

import com.eignex.koblas.KoblasEngine
import org.openjdk.jmh.runner.Runner
import org.openjdk.jmh.runner.options.OptionsBuilder
import org.openjdk.jmh.runner.options.TimeValue
import org.openjdk.jmh.util.Version
import java.util.concurrent.TimeUnit

internal actual fun resolveEngine(mode: BenchMode): KoblasEngine {
    val vectorModule = ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent
    return when (mode.raw) {
        "jvm-scalar" -> KoblasEngine.scalar
        "jvm-simd" -> requireNotNull(KoblasEngine.simd) {
            "requested jvm-simd engine requires JDK 25+ with --add-modules=jdk.incubator.vector"
        }
        // Selections rather than exact arms: their kernels follow this platform's measured cutoffs, and the
        // engine name in each row says which provider ran. Each arm names its selection, so it keeps measuring
        // the same policy when the shared default changes.
        "jvm-owned", "jvm-auto" -> {
            check(vectorModule) { "${mode.raw} must launch with jdk.incubator.vector" }
            KoblasEngine.select(mode.raw.removePrefix("jvm-"))
        }
        "jvm-auto-no-simd" -> {
            check(!vectorModule) { "${mode.raw} must launch without jdk.incubator.vector" }
            KoblasEngine.select("auto")
        }
        else -> error("unknown JVM mode ${mode.raw}")
    }
}

internal actual fun runtimeIdentity(): String = (
    "kotlin-${KotlinVersion.CURRENT}/jvm/${System.getProperty("java.vendor")}/" +
        System.getProperty("java.version")
    ).replace(',', '_')

/** Primitive callback shared with the Java JMH entry point. */
public class JvmCaseWork internal constructor(admission: ArmAdmission.Accepted, work: CaseWork) {
    private val operation = work.run
    internal val kernel = admission.kernel
    internal val provider = admission.provider

    /** Execute the prepared operation. */
    public fun run(): Double = operation()
}

/** Rebuild the selected workload in the measured JVM. */
public object JvmBenchmarkBridge {
    /** Resolve the exact mode and validate the workload before measurement. */
    @JvmStatic
    public fun create(mode: String, caseId: String): JvmCaseWork {
        val parsedMode = BenchMode.parse(mode)
        require(parsedMode.jvm) { "JMH supports only JVM benchmark modes" }
        val case = Cases.parseSingle(caseId)
        val engine = benchmarkEngine(parsedMode)
        // A rejection after admission means the route changed between the scan and the fork.
        return when (val admission = admitArm(case, engine, parsedMode.vendor != null)) {
            is ArmAdmission.Accepted -> JvmCaseWork(admission, denseWork(case, engine))
            is ArmAdmission.Declined -> error("arm declined $caseId in the measured fork: ${admission.reason}")
        }
    }
}

/** Run a single lab arm with fresh JMH forks and keep each measurement iteration. */
public fun main(args: Array<String>) {
    val settings = runnerSettings(args)
    require(settings.jvm)
    measure(settings, "jmh-average-time/${Version.getPlainVersion()}") {
        val options = OptionsBuilder()
            .include("^${Regex.escape(KoblasJmhBenchmark::class.java.name)}\\.run$")
            .param("benchmarkMode", settings.mode.raw)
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
