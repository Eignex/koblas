package com.eignex.koblas.bench

import com.eignex.koblas.KoblasEngine
import kotlin.math.max
import kotlin.time.TimeSource

private const val MAX_OPERATIONS = 1_000_000
private const val MIN_WARMUP_NANOS = 1_000_000L
private const val CALIBRATION_ATTEMPTS = 16
private const val BATCHES_PER_SAMPLE = 8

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
            val sample = measureSample(settings.targetNanos, calibration.operations) { runBatch(work, it) }
            sink += sample.sink
            sample.nanosPerOperation
        }
        if (sink == Double.POSITIVE_INFINITY) error("unreachable result sink")
        samples
    }
}

private data class Calibration(val operations: Int, val sink: Double)
internal data class Batch(val elapsed: Long, val sink: Double)
internal data class Sample(val nanosPerOperation: Double, val sink: Double)

// The operation cap bounds a single timed loop. Fast workloads may need many loops per sample.
internal inline fun measureSample(targetNanos: Long, operations: Int, run: (Int) -> Batch): Sample {
    var elapsed = 0L
    var count = 0L
    var sink = 0.0
    do {
        val batch = run(operations)
        elapsed += batch.elapsed
        count += operations
        sink += batch.sink
    } while (elapsed < targetNanos)
    return Sample(elapsed.toDouble() / count, sink)
}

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
    // Keep the overshoot below a typical batch even if calibration reaches the operation cap.
    val batchNanos = targetNanos / BATCHES_PER_SAMPLE
    var stableBatches = 0
    repeat(CALIBRATION_ATTEMPTS) {
        val batch = runBatch(work, operations)
        sink += batch.sink
        val acceptable = batch.elapsed in (batchNanos / 2)..(batchNanos * 2)
        stableBatches = if (acceptable) stableBatches + 1 else 0
        if (stableBatches == 2 || (operations == MAX_OPERATIONS && batch.elapsed <= batchNanos) ||
            (operations == 1 && batch.elapsed >= batchNanos)
        ) {
            return Calibration(operations, sink)
        }
        operations = adjustedOperations(operations, batch.elapsed, batchNanos)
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
