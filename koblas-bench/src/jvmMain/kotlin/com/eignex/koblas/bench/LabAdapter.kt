package com.eignex.koblas.bench

import com.eignex.koblas.Vendor
import com.eignex.lab.bench.*
import kotlinx.serialization.json.*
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

    override fun describe() = BenchDescriptor("koblas-bench", "Paired JVM and Native BLAS workloads")

    override fun plan(request: BenchRequest): List<LabCase> {
        val p = request.parameters
        require(p.keys.all { it in keys } && p.values.none { it.isBlank() || it.any(Char::isISOControl) })
        val platform = p["platform"] ?: "linux"
        val arch = p["arch"] ?: "x86_64"
        require(platform in setOf("linux", "mac", "windows") && arch in setOf("x86_64", "arm64"))
        val mode = p["mode"] ?: "jvm-owned"
        when (vendorFromMode(mode)) {
            Vendor.Accelerate -> require(platform == "mac")
            Vendor.OneMkl, Vendor.Aocl -> require(arch == "x86_64" && platform != "mac")
            Vendor.ArmPl -> require(arch == "arm64" && platform != "mac")
            else -> Unit
        }
        val timeout = p["case-timeout"]?.toLong() ?: 300L
        require(timeout in 1..7200)
        val resources = BenchResources(memoryMiB = 2048, timeoutSeconds = timeout,
            requiredTags = setOf("platform:$platform", "arch:$arch"))
        val inputs = mutableListOf<BenchInput>()
        val cases = p["case"]?.let {
            require("cases" !in p && "operation" !in p)
            listOf(Cases.parse(it).single())
        } ?: run {
            val path = p["cases"] ?: "koblas-bench/cases.txt"
            inputs += BenchInput(path, role = "cases")
            val root = System.getenv("LAB_WORKTREE")?.let(Path::of)
                ?: generateSequence(Path.of("").toAbsolutePath()) { it.parent }
                    .first { Files.isDirectory(it.resolve("koblas-bench/lab")) }
            Cases.parse(Files.readString(root.resolve(path))).filter {
                p["operation"] == null || it.operation == p["operation"]
            }
        }
        require(cases.isNotEmpty()) { "No workloads selected" }
        return cases.map { case ->
            val settings = Settings(mode, case, p)
            // A Native binary belongs to its revision's verified build, outside the shared workload inputs.
            val attributes = if (settings.jvm) emptyMap() else mapOf("nativeExecutable" to nativePath(platform, arch))
            LabCase(case.id, p + ("mode" to mode), resources,
                inputs = inputs, attributes = attributes)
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
        val settings = Settings(p.getValue("mode"), Cases.parse(case.id).single(), p)
        val command = buildList {
            if (settings.jvm) {
                add(Path.of(System.getProperty("java.home"), "bin", "java").toString())
                addAll(listOf("--enable-native-access=ALL-UNNAMED", "-XX:ActiveProcessorCount=1",
                    "-XX:+UseSerialGC", "-Xms512m", "-Xmx512m", "-Djava.io.tmpdir=${context.outputDirectory}"))
                if (settings.mode in setOf("jvm-simd", "jvm-owned", "jvm-auto")) add("--add-modules=jdk.incubator.vector")
                addAll(listOf("-cp", System.getProperty("java.class.path"), "com.eignex.koblas.bench.JvmRunnerKt"))
            } else {
                val path = nativePath(p["platform"] ?: "linux", p["arch"] ?: "x86_64")
                require(path == case.attributes["nativeExecutable"])
                add(requireNotNull(context.worktree).resolve(path).toString())
            }
            add("--case=${case.id}")
            add("--mode=${settings.mode}")
            for (key in timingKeys) p[key]?.let { add("--$key=$it") }
        }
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
            BenchResult(case.id, BenchStatus.FAILED, artifacts = log, message = "Invalid measurement: ${failure.message}")
        } catch (failure: NoSuchElementException) {
            BenchResult(case.id, BenchStatus.FAILED, artifacts = log, message = "Missing measurement")
        }
    }

    internal fun result(settings: Settings, record: JsonObject, requiredTags: Set<String>): BenchResult {
        val id = settings.case.id
        require(record.getValue("case").jsonPrimitive.content == id)
        require(record.getValue("mode").jsonPrimitive.content == settings.mode)
        // An emulated JVM can report a different architecture than the worker that launched it.
        val os = record.getValue("os").jsonPrimitive.content.lowercase()
        val platform = if (os == "macos") "mac" else os
        val arch = record.getValue("arch").jsonPrimitive.content.lowercase()
        require("platform:$platform" in requiredTags && "arch:$arch" in requiredTags) {
            "Measured $platform/$arch on a row requiring $requiredTags"
        }
        record["unsupported"]?.let {
            require(vendorFromMode(settings.mode) != null && "samplesNs" !in record)
            return BenchResult(id, BenchStatus.SKIPPED, details = record, message = it.jsonPrimitive.content)
        }
        for (field in listOf("provider", "kernel", "timing")) {
            require(!record[field]?.jsonPrimitive?.contentOrNull.isNullOrBlank()) { "Missing $field" }
        }
        val values = record.getValue("samplesNs").jsonArray.map { it.jsonPrimitive.double }.sorted()
        require(values.size.toLong() == settings.samples.toLong() * settings.forks)
        require(values.all { it.isFinite() && it > 0 })
        val median = values[(values.size - 1) / 2] / 2 + values[values.size / 2] / 2
        return BenchResult(id, BenchStatus.SUCCESS,
            metrics = listOf(BenchMetric("median_ns", median, "ns/op", MetricDirection.LOWER)), details = record)
    }
}
