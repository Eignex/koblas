package com.eignex.koblas.bench

import com.eignex.koblas.Vendor
import com.eignex.lab.bench.BenchCli
import com.eignex.lab.bench.BenchContext
import com.eignex.lab.bench.BenchDescriptor
import com.eignex.lab.bench.BenchInput
import com.eignex.lab.bench.BenchMetric
import com.eignex.lab.bench.BenchRequest
import com.eignex.lab.bench.BenchResources
import com.eignex.lab.bench.BenchResult
import com.eignex.lab.bench.BenchStatus
import com.eignex.lab.bench.BenchSuite
import com.eignex.lab.bench.MetricDirection
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.double
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.nio.file.Files
import java.nio.file.Path
import com.eignex.lab.bench.BenchCase as LabCase

/** Lab entry point for paired BLAS workloads. */
public object LabAdapter {
    /** Execute the lab bench protocol. */
    @JvmStatic
    public fun main(args: Array<String>): Unit = BenchCli.execute(KoblasLabSuite, args)
}

/** The lab pairs arms by workload, independently of the selected engine or revision. */
internal object KoblasLabSuite : BenchSuite {
    private val keys = timingKeys + setOf("mode", "platform", "arch", "case", "cases", "operation", "case-timeout")
    private const val DEFAULT_TIMEOUT_SECONDS = 300L
    private const val MAX_TIMEOUT_SECONDS = 7200L
    private const val CASE_MEMORY_MIB = 2048L

    override fun describe() = BenchDescriptor("koblas-bench", "Paired JVM and Native BLAS workloads")

    override fun plan(request: BenchRequest): List<LabCase> {
        val p = request.parameters
        require(p.keys.all { it in keys } && p.values.none { it.isBlank() || it.any(Char::isISOControl) })
        val platform = p["platform"] ?: "linux"
        val arch = p["arch"] ?: "x86_64"
        require(platform in setOf("linux", "mac", "windows") && arch in setOf("x86_64", "arm64"))
        val mode = BenchMode.parse(p["mode"] ?: "jvm-owned")
        validateVendorHost(mode.vendor, platform, arch)
        val timeout = p["case-timeout"]?.toLong() ?: DEFAULT_TIMEOUT_SECONDS
        require(timeout in 1..MAX_TIMEOUT_SECONDS)
        val resources = BenchResources(
            memoryMiB = CASE_MEMORY_MIB,
            timeoutSeconds = timeout,
            requiredTags = setOf("platform:$platform", "arch:$arch"),
        )
        val inputs = mutableListOf<BenchInput>()
        val cases = selectCases(p, inputs)
        require(cases.isNotEmpty()) { "No workloads selected" }
        return cases.map { case ->
            val settings = Settings(mode, case, p)
            // A Native binary belongs to its revision's verified build, outside the shared workload inputs.
            val attributes = if (settings.jvm) emptyMap() else mapOf("nativeExecutable" to nativePath(platform, arch))
            LabCase(
                case.id,
                p + ("mode" to mode.raw),
                resources,
                inputs = inputs,
                attributes = attributes,
            )
        }
    }

    private fun validateVendorHost(vendor: Vendor?, platform: String, arch: String) {
        when (vendor) {
            Vendor.Accelerate -> require(platform == "mac")
            Vendor.OneMkl, Vendor.Aocl -> require(arch == "x86_64" && platform != "mac")
            Vendor.ArmPl -> require(arch == "arm64" && platform != "mac")
            else -> Unit
        }
    }

    private fun selectCases(p: Map<String, String>, inputs: MutableList<BenchInput>): List<BenchCase> {
        p["case"]?.let {
            require("cases" !in p && "operation" !in p)
            return listOf(Cases.parseSingle(it))
        }
        val path = p["cases"] ?: "koblas-bench/cases.txt"
        inputs += BenchInput(path, role = "cases")
        val root = System.getenv("LAB_WORKTREE")?.let(Path::of)
            ?: generateSequence(Path.of("").toAbsolutePath()) { it.parent }
                .first { Files.isDirectory(it.resolve("koblas-bench/lab")) }
        return Cases.parse(Files.readString(root.resolve(path))).filter {
            p["operation"] == null || it.operation == p["operation"]
        }
    }

    private fun nativePath(platform: String, arch: String): String {
        val target = when ("$platform/$arch") {
            "linux/x86_64" -> "linuxX64"
            "linux/arm64" -> "linuxArm64"
            "mac/arm64" -> "macosArm64"
            "windows/x86_64" -> "mingwX64"
            else -> error("No Native target for $platform/$arch")
        }
        val suffix = if (platform == "windows") "exe" else "kexe"
        return "koblas-bench/build/bin/$target/releaseExecutable/koblas-bench.$suffix"
    }

    override fun run(case: LabCase, context: BenchContext): BenchResult {
        val p = case.parameters
        val settings = Settings(BenchMode.parse(p.getValue("mode")), Cases.parseSingle(case.id), p)
        val command = buildCommand(settings, case, context)
        val exit = context.process(command, "run.log")
        val log = listOf(context.artifact("run.log", "text/plain"))
        if (exit != 0) return BenchResult(case.id, BenchStatus.FAILED, artifacts = log, message = "Runner exited $exit")
        return try {
            val record = Files.newBufferedReader(context.outputDirectory.resolve("run.log")).useLines { lines ->
                lines.single { it.startsWith(RESULT_PREFIX) }.removePrefix(RESULT_PREFIX)
            }
            result(settings, Json.parseToJsonElement(record).jsonObject, case.resources.requiredTags)
                .copy(artifacts = log)
        } catch (failure: IllegalArgumentException) {
            val message = "Invalid measurement: ${failure.message}"
            BenchResult(case.id, BenchStatus.FAILED, artifacts = log, message = message)
        } catch (_: NoSuchElementException) {
            BenchResult(case.id, BenchStatus.FAILED, artifacts = log, message = "Missing measurement")
        }
    }

    private fun buildCommand(settings: Settings, case: LabCase, context: BenchContext): List<String> = buildList {
        val p = case.parameters
        if (settings.jvm) {
            add(Path.of(System.getProperty("java.home"), "bin", "java").toString())
            addAll(
                listOf(
                    "--enable-native-access=ALL-UNNAMED",
                    "-XX:ActiveProcessorCount=1",
                    "-XX:+UseSerialGC",
                    "-Xms512m",
                    "-Xmx512m",
                    "-Djava.io.tmpdir=${context.outputDirectory}",
                ),
            )
            if (settings.mode.needsVectorModule) add("--add-modules=jdk.incubator.vector")
            addAll(listOf("-cp", System.getProperty("java.class.path"), "com.eignex.koblas.bench.JvmRunnerKt"))
        } else {
            val path = nativePath(p["platform"] ?: "linux", p["arch"] ?: "x86_64")
            require(path == case.attributes["nativeExecutable"])
            add(requireNotNull(context.worktree).resolve(path).toString())
        }
        add("--case=${case.id}")
        add("--mode=${settings.mode.raw}")
        for (key in timingKeys) p[key]?.let { add("--$key=$it") }
    }

    internal fun result(settings: Settings, record: JsonObject, requiredTags: Set<String>): BenchResult {
        val id = settings.case.id
        require(record.getValue("case").jsonPrimitive.content == id)
        require(record.getValue("mode").jsonPrimitive.content == settings.mode.raw)
        // An emulated JVM can report a different architecture than the worker that launched it.
        val os = record.getValue("os").jsonPrimitive.content.lowercase()
        val platform = if (os == "macos") "mac" else os
        val arch = record.getValue("arch").jsonPrimitive.content.lowercase()
        require("platform:$platform" in requiredTags && "arch:$arch" in requiredTags) {
            "Measured $platform/$arch on a row requiring $requiredTags"
        }
        record["unsupported"]?.let {
            require(settings.mode.vendor != null && "samplesNs" !in record)
            return BenchResult(id, BenchStatus.SKIPPED, details = record, message = it.jsonPrimitive.content)
        }
        for (field in listOf("provider", "kernel", "timing")) {
            require(!record[field]?.jsonPrimitive?.contentOrNull.isNullOrBlank()) { "Missing $field" }
        }
        val values = record.getValue("samplesNs").jsonArray.map { it.jsonPrimitive.double }.sorted()
        require(values.size.toLong() == settings.samples.toLong() * settings.forks)
        require(values.all { it.isFinite() && it > 0 })
        val median = values[(values.size - 1) / 2] / 2 + values[values.size / 2] / 2
        return BenchResult(
            id,
            BenchStatus.SUCCESS,
            metrics = listOf(BenchMetric("median_ns", median, "ns/op", MetricDirection.LOWER)),
            details = record,
        )
    }
}
