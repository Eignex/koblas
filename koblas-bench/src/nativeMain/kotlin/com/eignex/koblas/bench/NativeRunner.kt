package com.eignex.koblas.bench

import com.eignex.koblas.KoblasEngine
import kotlin.math.max
import kotlin.time.TimeSource

private const val MAX_OPERATIONS = 1_000_000
private const val MIN_WARMUP_NANOS = 1_000_000L
private const val CALIBRATION_ATTEMPTS = 16

private val clockOrigin = TimeSource.Monotonic.markNow()
private fun nanoTime(): Long = clockOrigin.elapsedNow().inWholeNanoseconds

/** Exact portable and automatic arms on Kotlin/Native. */
internal actual fun resolveEngine(mode: BenchMode): KoblasEngine {
    require(!mode.jvm && mode.vendor == null) { "Native runner requires --mode=native or --mode=native-auto" }
    return if (mode.raw == "native-auto") KoblasEngine.select("auto") else KoblasEngine.scalar
}

internal actual fun runtimeIdentity(): String = "kotlin-native-${KotlinVersion.CURRENT}"

/** Run a single Native lab arm using calibrated batches so the clock stays outside the timed loop. */
public fun main(args: Array<String>) {
    val settings = runnerSettings(args)
    require(!settings.jvm)
    measure(settings, "native-calibrated") { engine ->
        val work = denseWork(settings.case, engine)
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

private data class Calibration(val operations: Int, val sink: Double)
private data class Batch(val elapsed: Long, val sink: Double)

private fun warmAndCalibrate(work: CaseWork, targetNanos: Long, warmupBatches: Int): Calibration {
    var operations = 1
    var sink = 0.0
    val warmupNanos = max(MIN_WARMUP_NANOS, targetNanos / 4)
    repeat(warmupBatches) {
        val deadline = nanoTime() + warmupNanos
        do {
            val batch = runBatch(work, operations)
            sink += batch.sink
            operations = adjustedOperations(operations, batch.elapsed, warmupNanos)
        } while (nanoTime() < deadline)
    }
    var stableBatches = 0
    repeat(CALIBRATION_ATTEMPTS) {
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
    return if (adjusted == operations && elapsed < targetNanos) {
        (operations + 1).coerceAtMost(MAX_OPERATIONS)
    } else {
        adjusted
    }
}
