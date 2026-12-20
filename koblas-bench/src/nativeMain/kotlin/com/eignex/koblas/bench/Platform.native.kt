package com.eignex.koblas.bench

import com.eignex.koblas.*
import com.eignex.koblas.internal.engine.*

/** Exact portable and standard/explicit combined arms, with selected binding provenance. */
internal actual fun resolveEngine(mode: String): Pair<KoblasEngine, String> {
    require(mode in NATIVE_ENGINE_MODES) { "Native runner requires --mode=native or --mode=native-auto" }
    val engine = if (mode == "native-auto") KoblasEngine.select("auto") else KoblasEngine.scalar
    return engine to engineIdentity(mode, engine)
}

internal actual fun runtimeIdentity(): String = "kotlin-native-${KotlinVersion.CURRENT}"

internal actual fun RoutingKey.provider(engine: KoblasEngine): String =
    engine.providerFor(operation, rows, columns, depth, contiguous, borrowed)
