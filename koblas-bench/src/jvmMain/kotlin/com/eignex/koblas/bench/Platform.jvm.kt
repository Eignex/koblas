package com.eignex.koblas.bench

import com.eignex.koblas.*
import com.eignex.koblas.KoblasEngine
import com.eignex.koblas.internal.engine.*
import com.eignex.koblas.internal.kernels.kernels
import java.nio.file.Files
import java.nio.file.Path

internal actual fun readTextFile(path: String): String = Files.readString(Path.of(path))

internal actual fun writeTextFile(path: String, text: String) {
    val target = Path.of(path)
    target.parent?.let(Files::createDirectories)
    Files.writeString(target, text)
}

internal actual fun resolveEngine(mode: String): Pair<KoblasEngine, String> {
    val engine = when (mode) {
        "jvm-scalar" -> KoblasEngine.scalar
        "jvm-simd" -> requireNotNull(KoblasEngine.simd) {
            "requested jvm-simd engine is unavailable; launch with jdk.incubator.vector"
        }
        // Selections rather than exact arms: their kernels follow this platform's measured cutoffs, and the
        // engine name in each row says which provider ran. Each arm names its selection, so it keeps measuring
        // the same policy when the shared default changes.
        "jvm-owned", "jvm-auto" -> {
            checkNotNull(KoblasEngine.simd) { "$mode must launch with jdk.incubator.vector" }
            KoblasEngine.select(mode.removePrefix("jvm-"))
        }
        "jvm-auto-no-simd" -> {
            check(KoblasEngine.simd == null) { "$mode must launch without jdk.incubator.vector" }
            KoblasEngine.select("auto")
        }
        else -> automaticVendorFromMode(mode)?.let { vendor ->
            check(KoblasEngine.simd == null) { "$mode must launch without jdk.incubator.vector" }
            val host = requireNotNull(KoblasEngine.exactVendor(vendor)) {
                "Requested ${vendor.vendorName} is unavailable"
            }
            val selected =
                standardEngine(EngineRuntime.Jvm,
                    vendorLookup = KoblasEngine::class.java.module.isNativeAccessEnabled, owned = null) { candidate ->
                    host.kernels.takeIf { candidate == vendor }
                }
            check(selected.providers.any { it.vendor == vendor }) { "Requested vendor is incompatible with this host" }
            selected.asEngine()
        } ?: error("unknown JVM mode $mode")
    }
    return engine to engineIdentity(mode, engine)
}

internal actual fun runtimeIdentity(): String =
    ("kotlin-${KotlinVersion.CURRENT}/jvm/${System.getProperty("java.vendor")}/" +
        System.getProperty("java.version")).replace(',', '_')

internal actual fun RoutingKey.provider(engine: KoblasEngine): String =
    engine.providerFor(operation, rows, columns, depth, contiguous, borrowed)
