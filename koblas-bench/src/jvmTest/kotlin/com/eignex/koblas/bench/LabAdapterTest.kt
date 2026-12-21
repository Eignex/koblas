package com.eignex.koblas.bench

import com.eignex.lab.bench.BenchMetric
import com.eignex.lab.bench.BenchRequest
import com.eignex.lab.bench.BenchStatus
import com.eignex.lab.bench.MetricDirection
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.add
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonArray
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class LabAdapterTest {
    private val tags = setOf("platform:linux", "arch:x86_64")
    private val id = "dot+4096+uniform"
    private val settings = Settings(BenchMode.parse("jvm-owned"), Cases.parseSingle(id), mapOf("samples" to "2"))
    private val record = buildJsonObject {
        put("os", "Linux")
        put("arch", "X86_64")
        put("case", id)
        put("mode", settings.mode.raw)
        put("provider", "jvm-simd")
        put("kernel", "owned/dot")
        put("timing", "arithmetic")
        putJsonArray("samplesNs") { for (value in listOf(9, 3, 1, 5)) add(value) }
    }

    @Test fun `engine arms share workload identity and inputs on each architecture`() {
        val hosts = listOf(
            Triple("linux", "arm64", "linuxArm64"),
            Triple("linux", "x86_64", "linuxX64"),
            Triple("mac", "arm64", "macosArm64"),
            Triple("windows", "x86_64", "mingwX64"),
        )
        for ((platform, arch, target) in hosts) {
            fun plan(mode: String) = KoblasLabSuite.plan(
                BenchRequest(
                    mapOf(
                        "platform" to platform,
                        "arch" to arch,
                        "operation" to "dot",
                        "mode" to mode,
                    ),
                ),
            )
            val baseline = plan("jvm-owned")
            val candidate = plan("native")

            assertTrue(baseline.isNotEmpty())
            assertEquals(baseline.map { it.id }, candidate.map { it.id })
            assertTrue(baseline.all { it.id.startsWith("dot+") && it.attributes.isEmpty() })
            for ((a, b) in baseline.zip(candidate)) {
                assertEquals(a.resources, b.resources)
                assertEquals(setOf("platform:$platform", "arch:$arch"), b.resources.requiredTags)
                assertEquals(a.inputs, b.inputs)
                assertEquals(listOf("cases"), b.inputs.map { it.role })
                assertTrue("/$target/" in b.attributes.getValue("nativeExecutable"))
            }
        }
    }

    @Test fun `one requested shape needs no inventory file`() {
        val case = KoblasLabSuite.plan(BenchRequest(mapOf("case" to id, "case-timeout" to "90"))).single()

        assertEquals(id, case.id)
        assertTrue(case.inputs.isEmpty())
        assertEquals("jvm-owned", case.parameters["mode"])
        assertEquals(90L, case.resources.timeoutSeconds)
    }

    @Test fun `incompatible platforms and ambiguous requests fail during planning`() {
        val invalidRequests = listOf(
            mapOf("mode" to "jvm-vendor-accelerate"),
            mapOf("mode" to "jvm-vendor-armpl"),
            mapOf("mode" to "native-vendor-onemkl", "arch" to "arm64"),
            mapOf("mode" to "jvm-simd,jvm-scalar"),
            mapOf("case" to id, "operation" to "dot"),
            mapOf("case" to id, "cases" to "koblas-bench/cases.txt"),
            mapOf("cases" to "../cases"),
            mapOf("case-timeout" to "7201"),
            mapOf("operation" to "missing"),
        )
        for (parameters in invalidRequests) {
            assertFailsWith<IllegalArgumentException>(parameters.toString()) {
                KoblasLabSuite.plan(BenchRequest(parameters))
            }
        }
    }

    @Test fun `lab returns the median across forks and preserves raw samples`() {
        val result = KoblasLabSuite.result(settings, record, tags)

        assertEquals(BenchStatus.SUCCESS, result.status)
        assertEquals(BenchMetric("median_ns", 4.0, "ns/op", MetricDirection.LOWER), result.metrics.single())
        assertEquals(record, result.details)
    }

    @Test fun `a different process architecture cannot count as a matching worker`() {
        assertFailsWith<IllegalArgumentException> {
            KoblasLabSuite.result(settings, record, setOf("platform:linux", "arch:arm64"))
        }
    }

    @Test fun `invalid or mismatched measurements cannot produce a timing`() {
        val mutations = listOf(
            "case" to JsonPrimitive("dot+64+uniform"),
            "mode" to JsonPrimitive("jvm-scalar"),
            "samplesNs" to JsonArray(emptyList()),
            "samplesNs" to JsonArray(List(4) { JsonPrimitive(0) }),
            "kernel" to JsonNull,
            "provider" to JsonNull,
        )
        for (change in mutations) {
            assertFailsWith<IllegalArgumentException> {
                KoblasLabSuite.result(settings, JsonObject(record + change), tags)
            }
        }
    }

    @Test fun `unsupported vendor workloads are untimed`() {
        val vendor = Settings(
            BenchMode.parse("native-vendor-openblas"),
            Cases.parseSingle("gemmt+16x16+uniform+uplo=L+transA=N+transB=N"),
            emptyMap(),
        )
        val result = KoblasLabSuite.result(
            vendor,
            buildJsonObject {
                put("os", "Linux")
                put("arch", "X86_64")
                put("case", vendor.case.id)
                put("mode", vendor.mode.raw)
                put("unsupported", "Backend does not supply Gemmt")
            },
            tags,
        )

        assertEquals(BenchStatus.SKIPPED, result.status)
        assertTrue(result.metrics.isEmpty())
    }
}
