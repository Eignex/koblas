package com.eignex.koblas.bench

import com.eignex.koblas.KoblasEngine
import com.eignex.koblas.internal.engine.OperatingSystem
import com.eignex.koblas.internal.engine.hostPlatform
import com.eignex.koblas.internal.engine.readLinuxCpuInfo
import com.eignex.koblas.internal.host.ThreadEvidence
import kotlinx.serialization.json.add
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonArray

internal expect fun resolveEngine(mode: BenchMode): KoblasEngine
internal expect fun runtimeIdentity(): String

internal const val RESULT_PREFIX = "koblas-result "
internal val timingKeys = setOf("warmups", "samples", "target-ms", "forks")
private const val NANOS_PER_MILLI = 1_000_000L
private const val MAX_TARGET_NANOS = 60_000_000_000L

/** One process measures one selected engine and workload. The lab owns repetition across arms. */
internal class Settings(val mode: BenchMode, val case: BenchCase, parameters: Map<String, String>) {
    val jvm: Boolean get() = mode.jvm
    val warmups = parameters["warmups"]?.toInt() ?: 5
    val samples = parameters["samples"]?.toInt() ?: 5
    val forks = parameters["forks"]?.toInt() ?: if (jvm) 2 else 1
    val targetNanos = (parameters["target-ms"]?.toInt() ?: 200) * NANOS_PER_MILLI

    init {
        require(warmups >= 0 && samples > 0 && forks > 0 && targetNanos in 1..MAX_TARGET_NANOS)
        require(jvm || forks == 1) { "Native measurements use one process per arm" }
    }
}

internal fun runnerSettings(args: Array<String>): Settings {
    val options = args.associate { it.substringBefore('=').removePrefix("--") to it.substringAfter('=') }
    require(options.size == args.size && options.keys.all { it in timingKeys || it == "case" || it == "mode" })
    return Settings(BenchMode.parse(options.getValue("mode")), Cases.parseSingle(options.getValue("case")), options)
}

internal inline fun measure(settings: Settings, harness: String, sample: (KoblasEngine) -> List<Double>) {
    val engine = benchmarkEngine(settings.mode)
    val admission = admitArm(settings.case, engine, settings.mode.vendor != null)
    val platform = hostPlatform()
    val cpuModel = if (platform.operatingSystem == OperatingSystem.Linux) readLinuxCpuInfo("model name") else null
    val result = buildJsonObject {
        put("case", settings.case.id)
        put("mode", settings.mode.raw)
        put("engine", engine.name)
        put("runtime", runtimeIdentity())
        put("warmups", settings.warmups)
        put("forks", settings.forks)
        put("samplesPerFork", settings.samples)
        put("targetMs", settings.targetNanos / NANOS_PER_MILLI)
        put("harness", harness)
        put("os", platform.operatingSystem.toString())
        put("arch", platform.architecture.toString())
        cpuModel?.let { put("cpu", it) }
        platform.cpuClass?.let { put("cpuClass", it.toString()) }
        when (admission) {
            is ArmAdmission.Declined -> put("unsupported", admission.reason)
            is ArmAdmission.Accepted -> {
                put("provider", admission.provider)
                put("kernel", admission.kernel)
                put("timing", admission.timingMode)
                val samples = sample(engine)
                require(samples.size.toLong() == settings.samples.toLong() * settings.forks)
                require(samples.all { it.isFinite() && it > 0 })
                putJsonArray("samplesNs") { samples.forEach { add(it) } }
            }
        }
    }
    val identity = engineIdentity(settings.mode.raw, engine)
    println("resolved implementation=$identity runtime=${runtimeIdentity()} harness=$harness")
    println("$RESULT_PREFIX$result")
}

/** Engine and host provenance printed on both runtimes. */
internal fun engineIdentity(mode: String, engine: KoblasEngine): String {
    val host = engine.host?.let {
        val label = if (it.threadEvidence == ThreadEvidence.Confirmed) "1-thread-confirmed" else "1-thread-unconfirmed"
        "/${it.vendor.vendorName}/${it.libraryPath}/${it.version}/threads=$label/"
    } ?: ""
    return "$mode/${engine.name}$host"
}
