package com.eignex.koblas.bench

import com.eignex.koblas.*
import com.eignex.koblas.internal.engine.*
import com.eignex.koblas.internal.host.ThreadEvidence
import com.eignex.koblas.internal.kernels.scalar.ScalarVectorKernels
import kotlin.math.max
import kotlin.time.TimeSource
import kotlinx.serialization.json.*

internal expect fun resolveEngine(mode: String): Pair<KoblasEngine, String>
internal expect fun runtimeIdentity(): String

private val clockOrigin = TimeSource.Monotonic.markNow()
internal fun nanoTime(): Long = clockOrigin.elapsedNow().inWholeNanoseconds

internal const val RESULT_PREFIX = "koblas-result "
internal val timingKeys = setOf("warmups", "samples", "target-ms", "forks")

/** One process measures one selected engine and workload. The lab owns repetition across arms. */
internal class Settings(val mode: String, val case: BenchCase, parameters: Map<String, String>) {
    val jvm = mode in JVM_ENGINE_MODES || vendorForRuntime(mode, JVM_VENDOR_PREFIX) != null
    val warmups = parameters["warmups"]?.toInt() ?: 5
    val samples = parameters["samples"]?.toInt() ?: 5
    val forks = parameters["forks"]?.toInt() ?: if (jvm) 2 else 1
    val targetNanos = (parameters["target-ms"]?.toInt() ?: 200) * 1_000_000L

    init {
        require(jvm || mode in NATIVE_ENGINE_MODES || vendorForRuntime(mode, NATIVE_VENDOR_PREFIX) != null) {
            "Unknown mode $mode"
        }
        require(warmups >= 0 && samples > 0 && forks > 0 && targetNanos in 1..60_000_000_000L)
        require(jvm || forks == 1) { "Native measurements use one process per arm" }
    }
}

internal fun runnerSettings(args: Array<String>): Settings {
    val options = args.associate { it.substringBefore('=').removePrefix("--") to it.substringAfter('=') }
    require(options.size == args.size && options.keys.all { it in timingKeys || it == "case" || it == "mode" })
    return Settings(options.getValue("mode"), Cases.parse(options.getValue("case")).single(), options)
}

/** The Native worker uses calibrated batches so the clock stays outside the timed loop. */
public fun main(args: Array<String>) {
    val settings = runnerSettings(args)
    require(!settings.jvm)
    measure(settings, "native-calibrated") { work ->
        val calibration = warmAndCalibrate(work, settings.targetNanos, settings.warmups)
        var sink = calibration.sink
        val samples = List(settings.samples) {
            val batch = runBatch(work, calibration.operations)
            sink += batch.sink
            batch.elapsed.toDouble() / calibration.operations
        }
        if (sink == Double.POSITIVE_INFINITY) error("unreachable result sink")
        samples
    }
}

internal inline fun measure(settings: Settings, harness: String, sample: (CaseWork) -> List<Double>) {
    val (engine, implementation) = benchmarkEngine(settings.mode)
    val arm = benchmarkArm(settings.case, engine, vendorFromMode(settings.mode) != null)
    val work = arm.work
    val platform = hostPlatform()
    val result = buildJsonObject {
        put("case", settings.case.id)
        put("mode", settings.mode)
        put("engine", engine.name)
        put("runtime", runtimeIdentity())
        put("warmups", settings.warmups)
        put("forks", settings.forks)
        put("samplesPerFork", settings.samples)
        put("targetMs", settings.targetNanos / 1_000_000L)
        put("harness", "$harness/$BENCHMARK_CALLBACK_ABI")
        put("os", platform.operatingSystem.toString())
        put("arch", platform.architecture.toString())
        cpuModel()?.let { put("cpu", it) }
        platform.cpuClass?.let { put("cpuClass", it.toString()) }
        sveVectorBits()?.let { put("sveBits", it) }
        if (work == null) {
            put("unsupported", checkNotNull(arm.reason))
        } else {
            put("provider", checkNotNull(work.provider))
            put("kernel", checkNotNull(work.kernel))
            put("timing", work.timingMode)
            val samples = sample(work)
            require(samples.size.toLong() == settings.samples.toLong() * settings.forks)
            require(samples.all { it.isFinite() && it > 0 })
            putJsonArray("samplesNs") { samples.forEach { add(it) } }
        }
    }
    println("resolved implementation=$implementation runtime=${runtimeIdentity()} harness=$harness/$BENCHMARK_CALLBACK_ABI")
    println("$RESULT_PREFIX$result")
}

private data class Calibration(val operations: Int, val sink: Double)
private data class Batch(val elapsed: Long, val sink: Double)

private fun warmAndCalibrate(work: CaseWork, targetNanos: Long, warmupBatches: Int): Calibration {
    var operations = 1
    var sink = 0.0
    val warmupNanos = max(1_000_000L, targetNanos / 4)
    repeat(warmupBatches) {
        val deadline = nanoTime() + warmupNanos
        do {
            val batch = runBatch(work, operations)
            sink += batch.sink
            operations = adjustedOperations(operations, batch.elapsed, warmupNanos)
        } while (nanoTime() < deadline)
    }
    var stableBatches = 0
    repeat(16) {
        val batch = runBatch(work, operations)
        sink += batch.sink
        val acceptable = batch.elapsed in (targetNanos / 2)..(targetNanos * 2)
        stableBatches = if (acceptable) stableBatches + 1 else 0
        if (stableBatches == 2 || (operations == MAX_OPERATIONS && batch.elapsed >= targetNanos / 2)) {
            return Calibration(operations, sink)
        }
        operations = adjustedOperations(operations, batch.elapsed, targetNanos)
    }
    return Calibration(operations, sink)
}

private fun runBatch(work: CaseWork, operations: Int): Batch {
    var sink = 0.0
    val start = nanoTime()
    repeat(operations) { sink += work.run() }
    return Batch(max(1L, nanoTime() - start), sink)
}

private fun adjustedOperations(operations: Int, elapsed: Long, targetNanos: Long): Int {
    val ratio = (targetNanos.toDouble() / elapsed).coerceIn(0.25, 4.0)
    val adjusted = (operations * ratio).toInt().coerceIn(1, MAX_OPERATIONS)
    return if (adjusted == operations &&
        elapsed < targetNanos) (operations + 1).coerceAtMost(MAX_OPERATIONS) else adjusted
}

/** Shape passed to the dispatcher for provider attribution outside timing. */
internal fun BenchCase.routingKey(): RoutingKey? {
    val selected = implementation ?: return null
    val transposedGemv = selected == EngineImplementation.GemvTransposed
    val vector = spec.level == 1
    val rows = dimension(if (transposedGemv) 1 else 0)
    val columns = when {
        vector -> 1
        operation in setOf("gemmt", "syrk", "syr2k") || dimensions.size == 1 -> rows
        else -> dimension(if (transposedGemv) 0 else 1)
    }
    val depth = when (selected) {
        EngineImplementation.Gemm -> dimension(2)
        EngineImplementation.Gemmt, EngineImplementation.Syrk, EngineImplementation.Syr2k -> dimension(1)
        EngineImplementation.Symm, EngineImplementation.Trmm, EngineImplementation.Trsm ->
            if (option("side", "L") == "R") columns else rows
        else -> 1
    }
    return RoutingKey(selected, rows, columns, depth, option("layout", "owned") == "borrowed", spec.level,
        stride == 1)
}

internal data class RoutingKey(
    val operation: EngineImplementation,
    val rows: Int,
    val columns: Int,
    val depth: Int,
    val borrowed: Boolean,
    val level: Int,
    val contiguous: Boolean,
) {
    override fun toString(): String = "$operation:$rows:$columns:$depth:$borrowed:$level:$contiguous"
}

internal expect fun RoutingKey.provider(engine: KoblasEngine): String

private const val MAX_OPERATIONS = 1_000_000

private val ThreadEvidence.label: String
    get() = if (this == ThreadEvidence.Confirmed) "1-thread-confirmed" else "1-thread-unconfirmed"

/** The same engine and host evidence on either runtime. */
internal fun engineIdentity(mode: String, engine: KoblasEngine): String {
    val host = engine.host?.let {
        "/${it.vendor.vendorName}/${it.libraryPath}/${it.version}/threads=${it.threadEvidence.label}"
    } ?: ""
    val byId = linkedMapOf<String, MutableSet<EngineImplementation>>()
    fun add(id: String, operations: Iterable<EngineImplementation>) {
        byId.getOrPut(id) { linkedSetOf() }.addAll(operations)
    }
    engine.host?.let { add(it.id, it.implementations) }
    engine.roles?.let { roles ->
        add(roles.vectors.id, roles.vectors.implementations)
        add(roles.panels.id, listOf(EngineImplementation.Panels))
        add(roles.products.id, listOf(EngineImplementation.Products))
        add(roles.triangular.id, listOf(EngineImplementation.Triangular))
        add(ScalarVectorKernels.id, EngineImplementation.entries)
    }
    val owned = byId.entries.joinToString("") { (id, operations) ->
        "/caps[$id:${operations.joinToString(",") { it.name }}]"
    }
    return "$mode/${engine.name}$host$owned"
}
